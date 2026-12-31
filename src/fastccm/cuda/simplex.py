"""
Simplex correlation scores through the kernels in `simplex.cu`.

The PyTorch path writes every distance to memory, selects neighbors from that
table and gathers their targets. Here a thread keeps its nearest points in
registers while it reads the library, and predictions go straight into running
sums, so the k neighbors of each query are the only intermediate result.

Memory. Next to the inputs, which FastCCM has loaded by then, the kernels work
inside an allowance taken from `memory_budget_gb` and from what is free on the
GPU. Sources, targets and, for one very long series, queries are scored in
batches that fit it. If an allocation fails all the same, because another
program took the memory, the batch is halved and work goes on where it stopped.
"""
import math
from importlib.resources import files

import numpy as np
import torch

from ..utils.runtime import format_bytes, is_oom_error
from .program import Program

MAX_NEIGHBORS = 64

_SEARCH_BLOCK, _PREDICT_BLOCK = 128, 64  # threads per block
_PREDICT_BLOCKS = 4096  # blocks aimed for in one `predict` launch
_COLLECTED = 8  # candidates a thread collects before it sorts them in
_MAX_GRID = 65535  # CUDA's limit on blocks along the second and third axis
_MIN_ALLOWANCE = 1 << 20  # not halved below this after failed allocations

_programs = {}


class KernelUnavailable(RuntimeError):
    """The kernels cannot be compiled or loaded on this machine."""


def _program(**constants):
    key = (torch.cuda.current_device(), *constants.items())
    program = _programs.get(key)
    if program is None:
        source = files(__package__).joinpath("simplex.cu").read_text(encoding="utf-8")
        try:
            program = Program(source, [f"-D{name}={value}" for name, value in constants.items()])
        except (RuntimeError, OSError, AttributeError) as error:
            if is_oom_error(error):
                raise
            program = KernelUnavailable(str(error))
        _programs[key] = program
    if isinstance(program, KernelUnavailable):
        raise program
    return program


def free_bytes(device, enough):
    """
    Bytes this process can still allocate: free on the GPU, or held by PyTorch
    without being in use. The second part is slow to ask for, so it is left out
    when the first is already `enough`.
    """
    free = torch.cuda.mem_get_info(device)[0]
    if free >= enough:
        return free
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def corr_scores(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                nbrs_num, library_sizes, exclusion_window, budget_bytes, logger):
    """
    Correlation scores with shape (n_sizes, E_y, n_Y, n_X), or None if some
    query has no usable neighbor. Large results are returned on the CPU.

    Inputs are centred float32 tensors on the GPU, shaped (series, time, width).
    Each entry of `library_sizes` scores the library made of that many leading
    rows of `X_lib` and `Y_lib`, so all sizes share one scan.
    """
    order = np.argsort(np.asarray(library_sizes), kind="stable")
    sizes = [int(library_sizes[i]) for i in order]
    with torch.cuda.device(X_lib.device):
        out = _Scorer(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                      nbrs_num, sizes, exclusion_window, budget_bytes, logger).run()
    if out is None or np.array_equal(order, np.arange(len(order))):
        return out
    return out[torch.as_tensor(np.argsort(order), device=out.device)]


class _Scorer:
    def __init__(self, X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                 nbrs_num, sizes, exclusion_window, budget_bytes, logger):
        self.X_lib, self.X_query, self.Y_lib, self.Y_query = X_lib, X_query, Y_lib, Y_query
        self.device, self.logger = X_lib.device, logger
        self.n_x, _, self.width = X_lib.shape
        self.n_q = X_query.shape[1]
        self.n_ts_y, _, self.e_y = Y_lib.shape
        self.n_y = self.n_ts_y * self.e_y
        self.n_sizes = len(sizes)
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
        self.failed = torch.zeros(1, dtype=torch.int32, device=self.device)

        # The inputs are there either way, so a budget they already fill still
        # leaves a quarter of itself for the work, as in the PyTorch path.
        inputs = sum(t.numel() * t.element_size() for t in (X_lib, X_query, Y_lib, Y_query))
        allowance = max(0.9 * budget_bytes - inputs, budget_bytes / 4)
        self.allowance = int(min(allowance, 0.8 * free_bytes(self.device, allowance / 0.8)))
        shape = (self.n_sizes, self.e_y, self.n_ts_y, self.n_x)
        if 4 * math.prod(shape) <= self.allowance / 2:
            self.out = self._new(shape)
            self.allowance -= 4 * math.prod(shape)
        else:
            self.out = torch.empty(shape)
        self.columns_kept = {}  # the target columns, when one block holds them all

    def run(self):
        done = 0
        while done < self.n_x:
            try:
                done = self._score_sources(done)
                continue
            except RuntimeError as error:
                if not is_oom_error(error) or self.allowance <= _MIN_ALLOWANCE:
                    raise
            # Out of the handler, where the tensors of the failed batch are gone.
            self.allowance = max(_MIN_ALLOWANCE, self.allowance // 2)
            torch.cuda.empty_cache()
            self.logger.info("GPU memory ran out at source %d; going on with batches of %s",
                             done, format_bytes(self.allowance))
        return None if self.failed.item() else self.out

    def _new(self, shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _padded(self, rows, out, dim):
        """Library `rows` copied to where the kernels expect them along `dim` of `out`."""
        for start, count, at in self.pieces:
            out.narrow(dim, at, count).copy_(rows.narrow(dim, start, count))
        return out

    def _plan(self, left):
        """How many of the `left` sources, of the queries and of the target columns to handle at once."""
        lib_rows, room = 4 * self.n_fours, self.allowance

        def column_bytes(columns, queries):  # twice, as they are copied while being laid out
            return 8 * -(-columns // 32) * 32 * (lib_rows + queries)

        table_row = 8 * self.n_sizes * self.k_even  # neighbors of one query
        library = 8 * lib_rows * self.width  # of one source, twice as well
        pair = 48 * self.n_sizes  # five float64 sums and two copies of the score

        columns = max(_PREDICT_BLOCK, int(room / 3 / column_bytes(32, self.n_q)) * 32)
        columns = min(self.n_y, _PREDICT_BLOCK * _MAX_GRID, columns)
        per_source = library + table_row * self.n_q + pair * columns
        sources = int((room - column_bytes(columns, self.n_q)) // per_source)
        if sources >= 1:
            return min(sources, left, _MAX_GRID), self.n_q, columns

        # Not even one source fits: take its queries in parts, adding up the sums.
        step = self.queries_per_block
        columns = min(self.n_y, max(_PREDICT_BLOCK, int(room / 3 / (pair + 8 * (lib_rows + step)))))
        rest = room - library - pair * columns - 40 * self.n_sizes * self.n_y - column_bytes(columns, 0)
        queries = int(rest // (table_row + 4 * self.width + 8 * columns)) // step * step
        return 1, min(self.n_q, max(step, queries)), columns

    def _target_blocks(self, columns):
        """(first, last) target dimension and (first, last) series of blocks of at most `columns` columns."""
        if self.n_ts_y <= columns:
            step = columns // self.n_ts_y
            return [(e, min(self.e_y, e + step), 0, self.n_ts_y) for e in range(0, self.e_y, step)]
        return [(e, e + 1, y, min(self.n_ts_y, y + columns))
                for e in range(self.e_y) for y in range(0, self.n_ts_y, columns)]

    def _columns(self, block, q0, q1, keep):
        """One block of targets as (library, queries, columns, stride), with time along the first axis."""
        if keep and block in self.columns_kept:
            return self.columns_kept[block]
        e0, e1, y0, y1 = block
        columns = (e1 - e0) * (y1 - y0)
        stride = -(-columns // 32) * 32

        def by_time(Y):
            return Y[y0:y1, :, e0:e1].permute(1, 2, 0).reshape(-1, columns)

        library = self._new((4 * self.n_fours, stride)).zero_()
        self._padded(by_time(self.Y_lib), library[:, :columns], 0)
        queries = self._new((q1 - q0, stride))
        queries[:, :columns] = by_time(self.Y_query[:, q0:q1])
        result = library, queries, columns, stride
        if keep:
            self.columns_kept[block] = result
        return result

    def _score_sources(self, x0):
        """Score the next sources, as many as fit, and return where to go on."""
        n_x, q_step, y_step = self._plan(self.n_x - x0)
        x1 = x0 + n_x
        rows = self.n_sizes * n_x  # every library size of every source
        blocks = self._target_blocks(y_step)
        all_queries = q_step >= self.n_q
        keep = all_queries and len(blocks) == 1
        if not keep or blocks[0] not in self.columns_kept:
            self.columns_kept.clear()
        self.logger.debug("Fused batch: sources [%d:%d) of %d, %d queries and %d target columns at once",
                          x0, x1, self.n_x, q_step, y_step)

        program = _program(E=self.width, K=self.k, QT=self.per_thread, SPLIT=self.split, CAP=_COLLECTED)
        waiting = max(_COLLECTED, self.k if self.split > 1 else 0)
        nbrs = self.nbrs[x0:x1].repeat(self.n_sizes)
        lib = self.X_lib.new_full((n_x, 4 * self.n_fours, self.width), float("nan"))
        lib = self._padded(self.X_lib[x0:x1], lib, 1)
        lib = lib.view(n_x, self.n_fours, 4, self.width).mT.contiguous()
        max_blocks = max(1, min(_PREDICT_BLOCKS, self.allowance // (8 * 40 * _PREDICT_BLOCK)))
        totals = {}
        for q0 in range(0, self.n_q, q_step):
            q1 = min(self.n_q, q0 + q_step)
            n_q = q1 - q0
            table = self._new((rows, n_q, self.k_even, 2))
            program.launch(
                "search", (-(-n_q // self.queries_per_block), n_x), _SEARCH_BLOCK,
                lib, self.X_query[x0:x1, q0:q1].contiguous(), self.lib_time, self.query_time[q0:q1],
                nbrs, self.ends, table, self.failed,
                self.n_fours, self.n_sizes, n_x, n_q, self.k_even, self.exclusion,
                shared=8 * self.per_thread * _SEARCH_BLOCK * waiting,
            )
            for block in blocks:
                y_lib, y_query, columns, stride = self._columns(block, q0, q1, keep)
                # More blocks than sources and targets give: split the queries.
                tiles = -(-columns // _PREDICT_BLOCK)
                parts = max(1, min(-(-n_q // 32), max_blocks // (rows * tiles)))
                part = -(-n_q // parts)
                parts = -(-n_q // part)
                sums = self._new((parts, 5, rows, columns), torch.float64)
                program.launch("predict", (rows, tiles, parts), _PREDICT_BLOCK,
                               table, nbrs, y_lib, y_query, sums, rows, n_q, columns, stride, self.k_even, part)
                del y_lib, y_query
                if not all_queries:
                    sums, parts = sums.sum(0, keepdim=True), 1
                    if q0:
                        sums += totals.pop(block)
                    if q1 < self.n_q:
                        totals[block] = sums
                        continue
                scores = self._new((columns, rows))
                program.launch("finish", (-(-rows * columns // 256),), 256,
                               sums, scores, parts, rows, columns, self.n_q)
                del sums
                e0, e1, y0, y1 = block
                scores = scores.view(e1 - e0, y1 - y0, self.n_sizes, n_x)
                self.out[:, e0:e1, y0:y1, x0:x1] = scores.permute(2, 0, 1, 3)
        return x1
