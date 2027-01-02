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
from .tree import Tree

MAX_NEIGHBORS = 64

_SEARCH_BLOCK, _PREDICT_BLOCK, _SHARED_BLOCK = 128, 32, 512  # threads per block
_COLUMNS = 64  # target columns per block of `predict`
_SOURCES = 1024  # scored at once if memory allows, even if that leaves room for fewer target columns
_PREDICT_BLOCKS = 16384  # pairs of a source and a block of columns aimed for in one `predict` launch
_SHARED_BLOCKS = 1024  # blocks aimed for in one `predict_shared` launch
_SHARED_FROM = 2048  # pairs as for _PREDICT_BLOCKS that `predict_shared` needs to be faster
_RUN = 256  # queries per float32 sum in the kernels
_COLLECTED = 8  # candidates a thread collects before it sorts them in
_PROBED = 8  # sources that tell whether trees are worth growing for the others of a batch
_WORTH = 0.5  # of the leaves: where a tree makes queries read more of them, a scan is faster


def scores(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
           nbrs_num, library_sizes, exclusion_window, metric, neighbor_search="auto", *, budget_bytes, logger):
    """
    Scores with shape (n_sizes, E_y, n_Y, n_X), or None if some query has no
    usable neighbor. "neg_nrmse" has one score for all of E_y. Large results are
    returned on the CPU. If `Y_query` is None, these are the predictions for a
    single library size instead, with shape (1, n_query, E_y, n_Y, n_X).

    Inputs are centred float32 tensors on the GPU, shaped (series, time, width).
    Each entry of `library_sizes` scores the library made of that many leading
    rows of `X_lib` and `Y_lib`, so all sizes share one scan.

    `neighbor_search` only affects speed: "scan" compares queries with the whole
    library, "tree" uses k-d trees, and "auto" trees where they pay off. Where a
    tree does not fit the memory, the library is scanned.

    To score several random libraries at once, `lib_time` and `query_time` have a
    row for each, and the inputs hold their series one after the other. Sources
    meet the targets of their own library, so n_X counts the sources of them all.
    """
    order = np.argsort(np.asarray(library_sizes), kind="stable")
    sizes = [int(library_sizes[i]) for i in order]
    with torch.cuda.device(X_lib.device):
        out = _Scorer(X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                      nbrs_num, sizes, exclusion_window, metric, neighbor_search, budget_bytes, logger).run()
    if out is None or np.array_equal(order, np.arange(len(order))):
        return out
    return out[torch.as_tensor(np.argsort(order), device=out.device)]


class _Scorer(BatchedScorer):
    def __init__(self, X_lib, X_query, Y_lib, Y_query, lib_time, query_time,
                 nbrs_num, sizes, exclusion_window, metric, neighbor_search, budget_bytes, logger):
        lib_time, query_time = lib_time.view(-1, lib_time.shape[-1]), query_time.view(-1, query_time.shape[-1])
        super().__init__(X_lib, X_query, Y_lib, Y_query, budget_bytes, len(sizes), metric, logger, len(lib_time))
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
        # Where each library row goes.
        self.places = torch.from_numpy(np.concatenate([
            np.arange(stop - start) + 4 * (end - -(-(stop - start) // 4))
            for start, stop, end in zip(starts, sizes, ends)])).to(self.device)
        self.ends = torch.as_tensor(ends, dtype=torch.int32, device=self.device)
        self.lib_time = self._padded(
            lib_time.int(), torch.full((self.n_draws, 4 * self.n_fours), -1, dtype=torch.int32, device=self.device), 1)
        self.query_time = query_time.int().contiguous()

        self.tree_rows, self.sorts_queries = 4 * int(ends.sum()), self.predicting
        if neighbor_search == "auto" and not self._trees_may_pay(self.per_draw):
            neighbor_search = "scan"
        self.neighbor_search = neighbor_search
        # Trees of one source, for all sizes, with the order of its queries.
        self.grown_bytes = 4 * self.n_q + sum(Tree.bytes(4 * int(end), self.width)[0] for end in ends)
        self._next_draw(0)
        if self.search != "scan":  # slow to ask for, and only trees need it
            self.before = torch.cuda.memory_allocated(self.device)

        # Libraries that are short enough stay in shared memory for eight target
        # columns per thread that shares a source.
        fit = 0 if self.keeps_all else max_shared_bytes(self.device.index) // (32 * 4 * self.n_fours)
        self.shared_lanes = next((lanes for lanes in (4, 2, 1) if lanes <= fit), 0)

    def _next_draw(self, draw):
        """Set up how to search the libraries of this draw."""
        self.draw, self.search, self.query_of_row = draw, self.neighbor_search, None
        if self.search != "scan" and not self.predicting:
            self.query_of_row = self._queries_in_library()
            self.sorts_queries = self.query_of_row is None
        self.tree_bytes = 0 if self.search == "scan" else self.grown_bytes

    def _padded(self, rows, out, dim):
        """Library `rows` copied to where the kernels expect them along `dim` of `out`."""
        rows = rows.narrow(dim, 0, len(self.places))
        if self.n_sizes == 1:
            out.narrow(dim, 0, len(self.places)).copy_(rows)
            return out
        return out.index_copy_(dim, self.places, rows)

    def _plan(self, x0):
        """How many sources from `x0` on, of the queries and of the target columns to handle at once."""
        lib_rows, room = 4 * self.n_fours, self.allowance
        left = self.per_draw - x0 % self.per_draw  # in this draw
        if self.predicting:
            return self._plan_predictions(
                left, 8 * lib_rows * self.width + self.tree_bytes, 8 * self.k_even + 4 * self.width,
                8 * lib_rows, self.queries_per_block)

        def column_bytes(columns, queries):  # twice, as they are copied while being laid out
            return 8 * -(-columns // 32) * 32 * (lib_rows + queries + self.keeps_all * self.n_q)

        table_row = 8 * self.n_sizes * self.k_even  # neighbors of one query
        library = 8 * lib_rows * self.width  # of one source, twice as well
        pair = self.kept_bytes * self.n_sizes

        # Many sources at a time share the target columns in the GPU's caches, so
        # these come first and then as many columns as still fit.
        def source_bytes(columns):  # its library is copied before there is anything else
            return self.tree_bytes + library / 2 + max(library / 2, table_row * self.n_q + pair * columns)

        def fitting(columns):  # sources next to these columns
            return max(0, int((room - column_bytes(columns, self.n_q)) // source_bytes(columns)))

        most = min(self.n_y, _COLUMNS * MAX_GRID)
        small = self.n_sizes * self.per_draw * -(-self.n_y // _COLUMNS) < _SHARED_FROM
        if small and left == self.per_draw and self.search == "scan" and not self.keeps_all:
            # One draw does not keep the GPU busy: take several.
            draws = min(self.n_draws - x0 // left, MAX_GRID // left,
                        int(room // (left * source_bytes(most) + column_bytes(most, self.n_q))))
            if draws > 1:
                return draws * left, self.n_q, most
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
        rest = room - library - self.tree_bytes - pair * columns - column_bytes(columns, 0)
        rest -= 8 * self.n_sums * self.n_sizes * self.n_y
        queries = int(rest // (table_row + 4 * self.width + 8 * columns)) // step * step
        return 1, min(self.n_q, max(step, queries)), columns

    def _columns(self, block, draws, q0, q1, keep):
        """One block of targets as (library, queries, columns, stride), the first two as [draw][time][column]."""
        if keep and (block, draws) in self.columns_kept:
            return self.columns_kept[block, draws]
        columns = (block[1] - block[0]) * self.e_y
        stride = -(-columns // 32) * 32
        targets = slice(*draws)
        library = self._new((draws[1] - draws[0], 4 * self.n_fours, stride)).zero_()
        self._padded(self._by_time(self.Y_lib, block, targets), library[..., :columns], 1)
        if self.predicting:
            library[..., :columns] -= self.mean[slice(*block)].reshape(-1)
            queries = library  # not read
        else:
            queries = self._new((len(library), q1 - q0, stride))
            queries[..., :columns] = self._by_time(self.Y_query[:, q0:q1], block, targets)
        result = library, queries, columns, stride
        if keep:
            self.columns_kept[block, draws] = result
        return result

    def _shared_lanes(self, program, rows, columns):
        """Threads per source for `predict_shared`, or 0 where `predict` is faster or the GPU too small."""
        lanes = self.shared_lanes
        if not lanes or rows * -(-columns // _COLUMNS) < _SHARED_FROM:
            return 0
        sources = _SHARED_BLOCK // lanes
        if rows < 0.7 * sources * -(-rows // sources) or program.max_threads("predict_shared") < _SHARED_BLOCK:
            return 0
        return lanes

    def _search_costs(self, n_x):
        """Roughly the time to scan the library for `n_x` sources and the time to grow trees, in ms on an H100."""
        rows = 4 * self.n_fours
        scan = 1e-6 * n_x * self.n_q * (0.8 + 1.7e-4 * self.width * rows)
        # Queries that are not in the library are sorted like one more tree.
        trees, points = self.n_sizes, self.tree_rows
        if self.sorts_queries:
            trees, points = trees + 1, points + self.n_q
        grow = trees + 1e-6 * n_x * points * (0.7 + 0.15 * self.width)
        return max(scan, 9e-5 * rows / self.split), grow

    def _trees_may_pay(self, n_x):
        scan, grow = self._search_costs(n_x)
        return self.n_q >= 64 and scan > 2.5 * grow

    def _queries_in_library(self):
        """The query made from the same time as each library row, or -1, or None if some query is not in the library."""
        lib_time, query_time = self.lib_time[self.draw], self.query_time[self.draw]
        latest = int(torch.maximum(lib_time.max(), query_time.max()))
        query_at = lib_time.new_full((latest + 2,), -1)  # the last entry is for padding, where lib_time is -1
        query_at[query_time.long()] = torch.arange(self.n_q, dtype=torch.int32, device=self.device)
        query_of_row = query_at[lib_time.long()]
        return query_of_row if int((query_of_row >= 0).sum()) == self.n_q else None

    def _grow(self, library):
        """Trees over the library [source][row][width], one for each size, or None if they do not fit."""
        trees = []
        for end in self.ends.tolist():
            kept, work = Tree.bytes(4 * end, self.width)
            if self._room() < kept * len(library) + work:
                return None
            trees.append(Tree(library[:, :4 * end], self._room() - kept * len(library)))
        return trees

    def _order(self, trees, sources, q0, q1):
        """The queries [q0, q1) of these sources in the order of the trees."""
        return trees[-1].order_of(self.X_query[sources, q0:q1], self.query_of_row, q0, self._room())

    def _launch_trees(self, trees, which, queries, order, query_time, nbrs, table, by_query, probe=0):
        """Search the trees of the sources `which`. A `probe` returns how many leaves each packet reads, on average."""
        program = load_program("tree.cu", E=self.width, K=self.k, CAP=_COLLECTED)
        n_x, n_order = order.shape
        opened = torch.zeros(n_x, dtype=torch.int32, device=self.device)
        for z, tree in enumerate(trees):
            program.launch(
                "search_tree", (-(-n_order * max(1, probe) // _SEARCH_BLOCK), len(which)), _SEARCH_BLOCK,
                tree.points, tree.rows, tree.boxes, tree.tops, which, queries, order,
                self.lib_time[self.draw], query_time,
                nbrs, table, self.failed, opened, tree.n_groups, tree.n_tops, n_x, queries.shape[1], n_order,
                self.k_even, self.exclusion, int(by_query), z, self.n_sizes, probe,
                shared=8 * _COLLECTED * _SEARCH_BLOCK)
        return opened / (n_order / 32)

    def _leaves_read(self, trees, sources, order):
        """Which part of the largest tree a packet of queries reads, for each source, from a few packets."""
        n_x, n_q = order.shape
        packets = n_q // 32
        step = max(1, packets // max(2, -(-32 // n_x)))
        some = order[:, :32 * packets].view(n_x, packets, 32)[:, step // 2::step].reshape(n_x, -1).contiguous()
        opened = self._launch_trees(
            trees, torch.arange(n_x, dtype=torch.int32, device=self.device), self.X_query[sources, :n_q].contiguous(),
            some, self.query_time[self.draw, :n_q], self.nbrs, self.failed, False,
            probe=min(16, max(1, trees[-1].n_groups // 2)))
        return opened / trees[-1].n_leaves

    def _choose_search(self, library, x0, n_q):
        """
        Which sources of this batch to scan and which to look up in trees, as
        (scanned, searched, trees, the order of the first n_q queries).
        """
        n_x = len(library)
        every = torch.arange(n_x, dtype=torch.int32, device=self.device)
        scan = every, every[:0], None, None  # every source
        if self.search == "scan":
            return scan
        if self.search == "auto":
            scan_time, grow_time = self._search_costs(n_x)
            if n_x > 2 * _PROBED and grow_time > 4:  # try a few sources first
                some = every[::-(-n_x // _PROBED)].long()
                trees = self._grow(library[some])
                if trees is None:
                    return scan
                share = self._leaves_read(trees, x0 + some, self._order(trees, x0 + some, 0, n_q))
                del trees
                if float((1 - share / _WORTH).clamp_min(0).mean()) * scan_time < grow_time:
                    return scan
        trees = self._grow(library)
        if trees is None:
            return scan
        sources = slice(x0, x0 + n_x)
        order = self._order(trees, sources, 0, n_q)
        if self.search == "auto":
            pays = self._leaves_read(trees, sources, order) < _WORTH
            if not pays.any():
                return scan
            return every[~pays], every[pays], trees, order
        return every[:0], every, trees, order

    def _score_sources(self, x0):
        """Score the next sources, as many as fit, and return where to go on."""
        if x0 // self.per_draw != self.draw:
            self._next_draw(x0 // self.per_draw)
        n_x, q_step, y_step = self._plan(x0)
        if self.search == "auto" and not self._trees_may_pay(n_x):
            self.search, self.tree_bytes = "scan", 0
            n_x, q_step, y_step = self._plan(x0)
        x1 = x0 + n_x
        draws = self._draws(x0, x1)
        per_draw = min(self.per_draw, n_x)  # in this batch
        rows = self.n_sizes * n_x  # every library size of every source
        blocks = self._target_blocks(y_step)
        all_queries = q_step >= self.n_q
        keep = (all_queries or self.predicting) and len(blocks) == 1
        if not keep or (blocks[0], (draws.start, draws.stop)) not in self.columns_kept:
            self.columns_kept.clear()
        self.logger.debug("Fused batch: sources [%d:%d) of %d, %d queries and %d target columns at once",
                          x0, x1, self.n_x, q_step, y_step)

        program = load_program("keep.cu", "simplex.cu", KEEP=self.keep, E=self.width, K=self.k,
                               QT=self.per_thread, SPLIT=self.split, CAP=_COLLECTED)
        waiting = max(_COLLECTED, self.k if self.split > 1 else 0)
        nbrs = self.nbrs[x0 % self.per_draw:][:per_draw].repeat(self.n_sizes * (n_x // per_draw))
        lib = self.X_lib.new_full((n_x, 4 * self.n_fours, self.width), float("nan"))
        lib = self._padded(self.X_lib[x0:x1], lib, 1)
        scanned, searched, trees, order = self._choose_search(lib, x0, min(self.n_q, q_step))
        lib = lib if len(scanned) == n_x else lib[scanned.long()]
        lib = lib.view(len(scanned), self.n_fours, 4, self.width).mT.contiguous()
        # As many blocks as for each draw alone, so that sums are split and rounded alike.
        max_blocks = max(1, min(_PREDICT_BLOCKS * (n_x // per_draw),
                                self.allowance // (64 * max(1, self.n_sums) * _COLUMNS)))
        # For "dcorr" a part of the queries waits for the others: that is for one block of targets at a time.
        waits = self.keeps_all and not self.predicting
        shared_lanes = 0 if n_x > per_draw else self._shared_lanes(program, rows, min(y_step, self.n_y))
        rounds = [[block] for block in blocks] if waits and not all_queries else [blocks]
        for blocks in rounds:
            kept = {}
            for q0 in range(0, self.n_q, q_step):
                q1 = min(self.n_q, q0 + q_step)
                n_q = q1 - q0
                queries = self.X_query[x0:x1, q0:q1].contiguous()
                query_time = self.query_time[draws, q0:q1].contiguous()
                if trees and not all_queries:
                    order = self._order(trees, slice(x0, x1), q0, q1)
                table = self._new((rows, n_q, self.k_even, 2))
                if trees:
                    self._launch_trees(trees, searched, queries, order, query_time, nbrs, table, shared_lanes > 0)
                if len(scanned):
                    program.launch(
                        "search", (-(-n_q // self.queries_per_block), len(scanned)), _SEARCH_BLOCK,
                        lib, scanned, queries, self.lib_time[draws], query_time, nbrs, self.ends, table, self.failed,
                        self.n_fours, self.n_sizes, n_x, n_q, self.k_even, self.exclusion, int(shared_lanes > 0),
                        per_draw,
                        shared=8 * self.per_thread * _SEARCH_BLOCK * waiting,
                    )
                for block in blocks:
                    y_lib, y_query, columns, stride = self._columns(block, (draws.start, draws.stop), q0, q1, keep)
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
                    targets = (y_lib, y_query, self._by_draw(self.mean, block, draws).contiguous(), out,
                               rows, n_q, columns, stride, self.k_even, part)
                    if shared_lanes:
                        program.launch("predict_shared", (tiles, parts, groups), _SHARED_BLOCK,
                                       table, *targets, shared_lanes, y_lib.shape[1],
                                       shared=32 * shared_lanes * y_lib.shape[1])
                    else:
                        program.launch("predict", (groups, tiles, parts), _PREDICT_BLOCK, table, nbrs, *targets, lanes,
                                       *((row, 0) if self.predicting else (self.row, q0)),
                                       y_lib.shape[1], n_x, per_draw)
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
