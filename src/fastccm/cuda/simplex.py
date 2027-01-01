"""
Simplex scores through the kernels in `simplex.cu`.

The PyTorch path writes every distance to memory, selects neighbors from that
table and gathers their targets. Here a thread keeps its nearest points in
registers while it reads the library, and predictions go straight into running
sums, so the k neighbors of each query are the only intermediate result.

Sources, targets and, for one very long series, queries are scored in batches
that fit the memory: see `BatchedScorer`.
"""
import math

import numpy as np
import torch

from .batches import MAX_GRID, BatchedScorer, KernelUnavailable, load_program  # noqa: F401
from .program import max_shared_bytes

MAX_NEIGHBORS = 64

_SEARCH_BLOCK, _PREDICT_BLOCK, _SHARED_BLOCK = 128, 32, 512  # threads per block
_COLUMNS = 64  # target columns per block of `predict`
_SOURCES = 1024  # scored at once if memory allows, even if that leaves room for fewer target columns
_PREDICT_BLOCKS = 16384  # pairs of a source and a block of columns aimed for in one `predict` launch
_SHARED_BLOCKS = 1024  # blocks aimed for in one `predict_shared` launch
_RUN = 256  # queries per float32 sum in the kernels
_COLLECTED = 8  # candidates a thread collects before it sorts them in


def scores(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
           nbrs_num, library_sizes, exclusion_window, metric, budget_bytes, logger):
    """
    Scores with shape (n_sizes, E_y, n_Y, n_X), or None if some query has no
    usable neighbor. "neg_nrmse" has one score for all of E_y. Large results are
    returned on the CPU. If `Y_query` is None, these are the predictions for a
    single library size instead, with shape (1, n_query, E_y, n_Y, n_X).

    Inputs are centred float32 tensors on the GPU, shaped (series, time, width).
    Each entry of `library_sizes` scores the library made of that many leading
    rows of `X_lib` and `Y_lib`, so all sizes share one scan.
    """
    order = np.argsort(np.asarray(library_sizes), kind="stable")
    sizes = [int(library_sizes[i]) for i in order]
    with torch.cuda.device(X_lib.device):
        out = _Scorer(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                      nbrs_num, sizes, exclusion_window, metric, budget_bytes, logger).run()
    if out is None or np.array_equal(order, np.arange(len(order))):
        return out
    return out[torch.as_tensor(np.argsort(order), device=out.device)]


class _Scorer(BatchedScorer):
    def __init__(self, X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                 nbrs_num, sizes, exclusion_window, metric, budget_bytes, logger):
        super().__init__(X_lib, X_query, Y_lib, Y_query, budget_bytes, len(sizes), metric, logger)
        if self.predicting:
            self._centre_library()
        self.nbrs = nbrs_num.int()
        self.k = int(nbrs_num.max())
        self.k_even = self.k + self.k % 2  # `predict` reads neighbors in pairs
        self.exclusion = -1 if exclusion_window is None else max(-1, min(math.floor(exclusion_window), 2**31 - 1))

        # A few queries over one long library do not keep a GPU busy, so there
        # the threads share out the library as well.
        gpu_threads = 256 * torch.cuda.get_device_properties(self.device).multi_processor_count
        few = self.n_sizes == 1 and self.n_x * self.n_q < gpu_threads and self.k <= 40
        self.split, self.per_thread = (4, 1) if few else (1, 2)
        self.queries_per_block = _SEARCH_BLOCK // self.split * self.per_thread

        # The kernel reads four library points at a time. Every size therefore
        # ends on a multiple of four, filled up with NaN rows, which are never
        # selected.
        starts = [0, *sizes[:-1]]
        ends = np.cumsum([-(-(stop - start) // 4) for start, stop in zip(starts, sizes)])
        self.n_fours = int(ends[-1])
        self.pieces = [(start, stop - start, 4 * int(end) - 4 * -(-(stop - start) // 4))
                       for start, stop, end in zip(starts, sizes, ends)]
        self.ends = torch.as_tensor(ends, dtype=torch.int32, device=self.device)
        self.lib_time = self._padded(
            lib_time.int(), torch.zeros(4 * self.n_fours, dtype=torch.int32, device=self.device), 0)
        self.query_time = query_time.int().contiguous()

        # Libraries that are short enough stay in shared memory for eight target
        # columns per thread that shares a source.
        fit = 0 if self.keeps_all else max_shared_bytes(self.device.index) // (32 * 4 * self.n_fours)
        self.shared_lanes = next((lanes for lanes in (4, 2, 1) if lanes <= fit), 0)

    def _padded(self, rows, out, dim):
        """Library `rows` copied to where the kernels expect them along `dim` of `out`."""
        for start, count, at in self.pieces:
            out.narrow(dim, at, count).copy_(rows.narrow(dim, start, count))
        return out

    def _plan(self, left):
        """How many of the `left` sources, of the queries and of the target columns to handle at once."""
        lib_rows, room = 4 * self.n_fours, self.allowance
        if self.predicting:
            return self._plan_predictions(left, 8 * lib_rows * self.width, 8 * self.k_even + 4 * self.width,
                                          8 * lib_rows, self.queries_per_block)

        def column_bytes(columns, queries):  # twice, as they are copied while being laid out
            return 8 * -(-columns // 32) * 32 * (lib_rows + queries + self.keeps_all * self.n_q)

        table_row = 8 * self.n_sizes * self.k_even  # neighbors of one query
        library = 8 * lib_rows * self.width  # of one source, twice as well
        pair = self.kept_bytes * self.n_sizes

        # Many sources at a time share the target columns in the GPU's caches, so
        # these come first and then as many columns as still fit.
        def source_bytes(columns):  # its library is copied before there is anything else
            return library / 2 + max(library / 2, table_row * self.n_q + pair * columns)

        def fitting(columns):  # sources next to these columns
            return max(0, int((room - column_bytes(columns, self.n_q)) // source_bytes(columns)))

        most = min(self.n_y, _COLUMNS * MAX_GRID)
        sources = min(left, MAX_GRID, fitting(most))
        if sources >= min(left, _SOURCES):
            return sources, self.n_q, most
        sources = min(left, _SOURCES, fitting(min(most, 4 * _COLUMNS)) or fitting(min(most, _COLUMNS)))
        block = _SHARED_BLOCK // self.shared_lanes if self.shared_lanes else 1
        if sources > block:
            sources -= sources % block  # whole blocks of `predict_shared`
        if sources >= 1:
            rest = room - sources * source_bytes(0)
            columns = int(rest // (sources * pair + column_bytes(32, self.n_q) / 32)) // _COLUMNS * _COLUMNS
            return sources, self.n_q, min(most, max(_COLUMNS, columns))

        # Not even one source fits: take its queries in parts, adding up the sums.
        step = self.queries_per_block
        columns = min(self.n_y, max(_COLUMNS, int(room / 3 / (pair + 8 * (lib_rows + step)))))
        rest = room - library - pair * columns - 8 * self.n_sums * self.n_sizes * self.n_y - column_bytes(columns, 0)
        queries = int(rest // (table_row + 4 * self.width + 8 * columns)) // step * step
        return 1, min(self.n_q, max(step, queries)), columns

    def _columns(self, block, q0, q1, keep):
        """One block of targets as (library, queries, columns, stride), with time along the first axis."""
        if keep and block in self.columns_kept:
            return self.columns_kept[block]
        columns = (block[1] - block[0]) * self.e_y
        stride = -(-columns // 32) * 32
        library = self._new((4 * self.n_fours, stride)).zero_()
        self._padded(self._by_time(self.Y_lib, block), library[:, :columns], 0)
        if self.predicting:
            library[:, :columns] -= self.mean[slice(*block)].reshape(-1)
            queries = library  # not read
        else:
            queries = self._new((q1 - q0, stride))
            queries[:, :columns] = self._by_time(self.Y_query[:, q0:q1], block)
        result = library, queries, columns, stride
        if keep:
            self.columns_kept[block] = result
        return result

    def _shared_lanes(self, program, rows, columns):
        """Threads per source for `predict_shared`, or 0 where `predict` is faster or the GPU too small."""
        lanes = self.shared_lanes
        if not lanes or rows * -(-columns // _COLUMNS) < 2048:
            return 0
        sources = _SHARED_BLOCK // lanes
        if rows < 0.7 * sources * -(-rows // sources) or program.max_threads("predict_shared") < _SHARED_BLOCK:
            return 0
        return lanes

    def _score_sources(self, x0):
        """Score the next sources, as many as fit, and return where to go on."""
        n_x, q_step, y_step = self._plan(self.n_x - x0)
        x1 = x0 + n_x
        rows = self.n_sizes * n_x  # every library size of every source
        blocks = self._target_blocks(y_step)
        all_queries = q_step >= self.n_q
        keep = (all_queries or self.predicting) and len(blocks) == 1
        if not keep or blocks[0] not in self.columns_kept:
            self.columns_kept.clear()
        self.logger.debug("Fused batch: sources [%d:%d) of %d, %d queries and %d target columns at once",
                          x0, x1, self.n_x, q_step, y_step)

        program = load_program("keep.cu", "simplex.cu", KEEP=self.keep, E=self.width, K=self.k,
                               QT=self.per_thread, SPLIT=self.split, CAP=_COLLECTED)
        waiting = max(_COLLECTED, self.k if self.split > 1 else 0)
        nbrs = self.nbrs[x0:x1].repeat(self.n_sizes)
        lib = self.X_lib.new_full((n_x, 4 * self.n_fours, self.width), float("nan"))
        lib = self._padded(self.X_lib[x0:x1], lib, 1)
        lib = lib.view(n_x, self.n_fours, 4, self.width).mT.contiguous()
        max_blocks = max(1, min(_PREDICT_BLOCKS, self.allowance // (64 * max(1, self.n_sums) * _COLUMNS)))
        # For "dcorr" a part of the queries waits for the others: that is for one block of targets at a time.
        waits = self.keeps_all and not self.predicting
        shared_lanes = self._shared_lanes(program, rows, min(y_step, self.n_y))
        rounds = [[block] for block in blocks] if waits and not all_queries else [blocks]
        for blocks in rounds:
            kept = {}
            for q0 in range(0, self.n_q, q_step):
                q1 = min(self.n_q, q0 + q_step)
                n_q = q1 - q0
                table = self._new((rows, n_q, self.k_even, 2))
                program.launch(
                    "search", (-(-n_q // self.queries_per_block), n_x), _SEARCH_BLOCK,
                    lib, self.X_query[x0:x1, q0:q1].contiguous(), self.lib_time, self.query_time[q0:q1],
                    nbrs, self.ends, table, self.failed,
                    self.n_fours, self.n_sizes, n_x, n_q, self.k_even, self.exclusion, int(shared_lanes > 0),
                    shared=8 * self.per_thread * _SEARCH_BLOCK * waiting,
                )
                for block in blocks:
                    y_lib, y_query, columns, stride = self._columns(block, q0, q1, keep)
                    # More blocks than sources and targets give: split the queries.
                    if shared_lanes:
                        tiles, groups = -(-columns // (8 * shared_lanes)), -(-rows * shared_lanes // _SHARED_BLOCK)
                        parts = min(-(-_SHARED_BLOCKS // (tiles * groups)),
                                    self.allowance // (64 * self.n_sums * rows * columns))
                    else:
                        lanes = next(n for n in (1, 2, 4, 8, 16) if n == 16 or 4 * n >= columns)
                        tiles, groups = -(-columns // _COLUMNS), -(-rows * lanes // _PREDICT_BLOCK)
                        parts = min(-(-n_q // 32), max_blocks // (rows * tiles))
                    part = -(-n_q // max(1, parts))
                    # Whole sums, so that scores do not depend on the parts. Predictions are stored four at a time.
                    whole = _RUN if shared_lanes or part > _RUN else 4 if self.keeps_all else 1
                    part = -(-part // whole) * whole
                    parts = -(-n_q // part)
                    if self.predicting:
                        row = -(-n_q // 4) * 4
                        out = self._new((rows, columns, row))
                    elif not self.keeps_all:
                        out = self._new((parts, self.n_sums, rows, columns), torch.float64)
                    elif q0:
                        out = kept[block]
                    else:
                        out = self._new((rows, columns, self.row))
                    targets = (y_lib, y_query, self.mean[slice(*block)], out,
                               rows, n_q, columns, stride, self.k_even, part)
                    if shared_lanes:
                        program.launch("predict_shared", (tiles, parts, groups), _SHARED_BLOCK,
                                       table, *targets, shared_lanes, len(y_lib), shared=32 * shared_lanes * len(y_lib))
                    else:
                        program.launch("predict", (groups, tiles, parts), _PREDICT_BLOCK, table, nbrs, *targets, lanes,
                                       *((row, 0) if self.predicting else (self.row, q0)))
                    del targets
                    del y_lib, y_query
                    if self.predicting:
                        out = out.view(n_x, -1, self.e_y, row)[..., :n_q].permute(3, 2, 1, 0)
                        self._store_predictions(out, q0, q1, block, x0, x1)
                        del out
                        continue
                    if not (self.keeps_all or all_queries):
                        out = out.sum(0, keepdim=True)
                        if q0:
                            out += kept[block]
                    kept[block] = out
                    del out
                    if q1 == self.n_q:
                        self._store(program, kept.pop(block), block, x0, x1)
        return x1
