"""
S-Map scores through the kernels in `smap.cu`.

The PyTorch path solves the local regression of every query for every target.
Here each query solves one system, which turns its weights into what each
library point adds to a prediction, and one matrix product then predicts all
targets. Weights are computed without storing distances.
"""
import math

import torch

from .batches import MAX_GRID, BatchedScorer, KernelUnavailable, load_program  # noqa: F401

_BLOCK = 64  # threads per block of `weigh`, `project` and `score`
_SCORE_BLOCKS = 4096  # blocks aimed for in one `score` launch


def scores(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
           theta, ridge, exclusion_window, metric, budget_bytes, logger):
    """
    Scores with shape (1, E_y, n_Y, n_X), or None if some query has no usable
    library point. "neg_nrmse" has one score for all of E_y. Large results are
    returned on the CPU. If `Y_query` is None, these are the predictions instead,
    with shape (1, n_query, E_y, n_Y, n_X).

    Inputs are float32 tensors on the GPU, shaped (series, time, width), and
    centred unless there is a ridge penalty.
    """
    with torch.cuda.device(X_lib.device):
        return _Scorer(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                       theta, ridge, exclusion_window, metric, budget_bytes, logger).run()


class _Scorer(BatchedScorer):
    def __init__(self, X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                 theta, ridge, exclusion_window, metric, budget_bytes, logger):
        super().__init__(X_lib, X_query, Y_lib, Y_query, budget_bytes, 1, metric, logger)
        self.theta, self.ridge = -1.0 if theta is None else float(theta), float(ridge)
        if self.predicting and not self.ridge > 0:  # a penalty also shrinks the intercept
            self._centre_library()
        self.exclusion = -1 if exclusion_window is None else max(-1, min(math.floor(exclusion_window), 2**31 - 1))
        self.n_fours = -(-self.n_lib // 4)  # the kernels read four library points at a time
        self.lib_rows = 4 * self.n_fours
        self.lib_time = self._padded(lib_time.int(), 0)
        self.query_time = query_time.int().contiguous()
        self.per_block = 4 if self.width <= 24 else 2 if self.width <= 48 else 1  # queries, as registers allow
        self.design = self.width + 1  # columns of the regression, with the intercept
        self.left, self.right = torch.triu_indices(self.design, self.design, device=self.device)
        self.diagonal = torch.nonzero(self.left == self.right)[:, 0]

    def _padded(self, rows, dim):
        """`rows` with zeros after the last library point along `dim`, up to a multiple of four."""
        shape = list(rows.shape)
        shape[dim] = self.lib_rows
        out = torch.zeros(shape, dtype=rows.dtype, device=self.device)
        out.narrow(dim, 0, self.n_lib).copy_(rows)
        return out

    def _plan(self, left):
        """How many of the `left` sources, of the queries and of the target columns to handle at once."""
        pairs, room = len(self.left), self.allowance
        if self.predicting:
            return self._plan_predictions(
                left, 8 * self.lib_rows * (self.width + 1 + pairs),
                4 * self.lib_rows + 12 * pairs + 20 * self.design, 8 * self.lib_rows, self.per_block)

        def column_bytes(columns):  # twice, as they are copied while being laid out
            return 8 * columns * (self.lib_rows + self.n_q + self.keeps_all * self.n_q)

        columns = min(self.n_y, MAX_GRID * _BLOCK, max(_BLOCK, int(room / 3 / column_bytes(1))))
        per_query = 4 * self.lib_rows + 12 * pairs + 20 * self.design + 4 * columns
        per_source = 8 * self.lib_rows * (self.width + 1 + pairs) + self.kept_bytes * columns
        rest = room - column_bytes(columns)
        sources = int(rest // (per_source + per_query * self.n_q))
        if sources >= 1:
            return min(sources, left, MAX_GRID), self.n_q, columns
        # Not even one source fits: take its queries in parts, adding up the sums.
        queries = int((rest - per_source - 8 * self.n_sums * self.n_y) // per_query) // self.per_block * self.per_block
        return 1, min(self.n_q, max(self.per_block, queries)), columns

    def _columns(self, block, keep):
        """One block of targets with time along the first axis: library and queries."""
        if keep and block in self.columns_kept:
            return self.columns_kept[block]
        library = self._padded(self._by_time(self.Y_lib, block)[0], 0)
        if self.predicting:
            library -= self.mean[slice(*block)].reshape(-1)
        result = library, None if self.predicting else self._by_time(self.Y_query, block)[0]
        if keep:
            self.columns_kept[block] = result
        return result

    def _score_sources(self, x0):
        """Score the next sources, as many as fit, and return where to go on."""
        n_x, q_step, y_step = self._plan(self.n_x - x0)
        x1 = x0 + n_x
        blocks = self._target_blocks(y_step)
        keep = len(blocks) == 1
        if not keep:
            self.columns_kept.clear()
        self.logger.debug("S-Map batch: sources [%d:%d) of %d, %d queries and %d target columns at once",
                          x0, x1, self.n_x, q_step, y_step)

        program = load_program("keep.cu", "smap.cu", KEEP=self.keep, E=self.width, QT=self.per_block)
        design = self._padded(self.X_lib[x0:x1], 1)
        lib = design.view(n_x, self.n_fours, 4, self.width).mT.contiguous()
        design = torch.cat([torch.ones_like(design[:, :, :1]), design], dim=2)
        products = design.index_select(2, self.left).mul_(design.index_select(2, self.right))
        del design
        # For "dcorr" a part of the queries waits for the others: that is for one block of targets at a time.
        waits = self.keeps_all and not self.predicting
        rounds = [[block] for block in blocks] if waits and q_step < self.n_q else [blocks]
        for blocks in rounds:
            kept = {}
            for q0 in range(0, self.n_q, q_step):
                q1 = min(self.n_q, q0 + q_step)
                n_q = q1 - q0
                query = self.X_query[x0:x1, q0:q1].contiguous()
                table = self._local_models(program, lib, products, query, self.query_time[q0:q1])
                for block in blocks:
                    y_lib, y_query = self._columns(block, keep)
                    columns = y_lib.shape[1]
                    predicted = table.view(-1, self.lib_rows) @ y_lib
                    if self.predicting:
                        predicted = predicted.view(n_x, n_q, -1, self.e_y).permute(1, 3, 2, 0)
                        self._store_predictions(predicted, q0, q1, block, x0, x1)
                        del predicted, y_lib, y_query
                        continue
                    if self.keeps_all:
                        if not q0:
                            kept[block] = self._new((n_x, columns, self.row))
                        kept[block][..., q0:q1] = predicted.view(n_x, n_q, columns).mT
                    else:
                        tiles = -(-columns // _BLOCK)
                        # More blocks than sources and targets give: split the queries.
                        parts = max(1, min(-(-n_q // 32), _SCORE_BLOCKS // (n_x * tiles)))
                        part = -(-n_q // parts)
                        parts = -(-n_q // part)
                        sums = self._new((parts, self.n_sums, n_x, columns), torch.float64)
                        program.launch("score", (n_x, tiles, parts), _BLOCK, predicted, y_query[q0:q1].contiguous(),
                                       self.mean[slice(*block)], sums, n_x, n_q, columns, part)
                        if q_step < self.n_q:
                            sums = sums.sum(0, keepdim=True)
                            if q0:
                                sums += kept[block]
                        kept[block] = sums
                        del sums
                    del predicted, y_lib, y_query
                    if q1 == self.n_q:
                        self._store(program, kept.pop(block), block, x0, x1)
                del table
        return x1

    def _local_models(self, program, lib, products, query, query_time):
        """What every library point adds to each query's prediction, shaped (sources, queries, library)."""
        n_x, n_q, _ = query.shape
        rows, grid = n_x * n_q, (-(-n_q // self.per_block), n_x)
        table = self._new((n_x, n_q, self.lib_rows))
        program.launch("weigh", grid, _BLOCK, lib, query, self.lib_time, query_time, table, self.failed,
                       self.n_lib, n_q, self.exclusion, self.theta, not self.ridge > 0)
        normal = self._new((len(self.left), rows), torch.float64)
        normal.copy_(torch.bmm(table, products).view(rows, -1).T)
        if self.ridge > 0:
            normal[self.diagonal] += self.ridge
        model = self._new((rows, self.design))
        program.launch("solve", (-(-rows // 256),), 256,
                       normal, self._new((2 * self.design, rows), torch.float64), query, model, rows)
        program.launch("project", grid, _BLOCK, lib, model, table, self.n_fours, n_q)
        return table
