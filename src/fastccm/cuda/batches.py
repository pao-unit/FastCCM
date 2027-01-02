"""
What the simplex and the S-Map kernels share: compiled programs, scoring sources
in batches that fit the GPU's memory, the metrics, and returning predictions.
"""
import math
from importlib.resources import files

import torch

from ..utils.metrics import KERNEL_KEEPS
from ..utils.runtime import format_bytes, is_oom_error
from .program import Program

_MIN_ALLOWANCE = 1 << 20  # not halved below this after failed allocations
_SUMMED = ("corr", "mse", "rmse", "mae", "neg_nrmse")  # metrics as `finish` in keep.cu numbers them
MAX_GRID = 65535  # CUDA's limit on blocks along the second and third axis

_programs = {}


class KernelUnavailable(RuntimeError):
    """The kernels cannot be compiled or loaded on this machine."""


def load_program(*names, **constants):
    """The kernels in these files, compiled for these values of their constants, on the current device."""
    key = (names, torch.cuda.current_device(), *constants.items())
    program = _programs.get(key)
    if program is None:
        source = "".join(files(__package__).joinpath(name).read_text(encoding="utf-8") for name in names)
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


class BatchedScorer:
    """
    Fills `self.out` batch by batch: scores shaped (n_sizes, E_y, n_Y, n_X), or
    without `Y_query` the predictions, shaped (1, n_query, E_y, n_Y, n_X).

    Next to the inputs, which FastCCM has loaded by then, a batch stays inside
    `self.allowance`, taken from `memory_budget_gb` and from what is free on the
    GPU. If an allocation fails all the same, because another program took the
    memory, the allowance is halved and work goes on where it stopped.

    Subclasses provide `_score_sources(x0)`, which scores as many sources from
    `x0` on as fit and returns where to go on. What their kernels keep of the
    predictions, sums or for "dcorr" all of them, they hand to `_store`, and
    predictions to return to `_store_predictions`.

    With `n_draws` > 1 the inputs hold the same series once for each of several
    random libraries, one after the other. Sources then only meet the targets of
    their own draw, and a batch is either whole draws or part of one.
    """

    def __init__(self, X_lib, X_query, Y_lib, Y_query, budget_bytes, n_sizes, metric, logger, n_draws=1):
        self.X_lib, self.X_query, self.Y_lib, self.Y_query = X_lib, X_query, Y_lib, Y_query
        self.device, self.logger = X_lib.device, logger
        self.n_x, self.n_lib, self.width = X_lib.shape
        self.n_q = X_query.shape[1]
        self.n_ts_y, _, self.e_y = Y_lib.shape
        self.n_ts_y //= n_draws
        self.n_draws, self.per_draw = n_draws, self.n_x // n_draws
        self.n_y = self.n_ts_y * self.e_y
        self.n_sizes, self.metric = n_sizes, metric
        self.predicting = Y_query is None
        self.keep, self.n_sums = KERNEL_KEEPS["dcorr" if self.predicting else metric]
        self.keeps_all = self.n_sums == 0  # predictions, not sums
        self.row = -(-self.n_q // 4) * 4  # of predictions, which are read four at a time
        self.failed = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.columns_kept = {}  # the target columns, when one block holds them all

        # The inputs are there either way, so a budget they already fill still
        # leaves a quarter of itself for the work, as in the PyTorch path.
        inputs = sum(t.numel() * t.element_size() for t in (X_lib, X_query, Y_lib, Y_query) if t is not None)
        allowance = max(0.9 * budget_bytes - inputs, budget_bytes / 4)
        self.allowance = int(min(allowance, 0.8 * free_bytes(self.device, allowance / 0.8)))
        shape = (n_sizes, 1 if metric == "neg_nrmse" else self.e_y, self.n_ts_y, self.n_x)
        if self.predicting:
            shape = (1, self.n_q, self.e_y, self.n_ts_y, self.n_x)
        if 4 * math.prod(shape) <= self.allowance / 2:
            self.out = self._new(shape)
            self.allowance -= 4 * math.prod(shape)
        else:
            self.out = torch.empty(shape)
        # What a source and a target column take until they are scored. Adding up squares in
        # float64 takes a copy of the predictions and one in float64.
        self.kept_bytes = 16 * self.row + 48 * -(-self.n_q // 256) + 64 if self.keeps_all else 16 * self.n_sums + 8
        self._sum_targets()

    def run(self):
        """The result, or None if some query had no usable neighbor. A large one is on the CPU."""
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

    def _room(self):
        """What is left of the allowance, in bytes. `self.before` is what was allocated before the first batch."""
        return self.allowance - (torch.cuda.memory_allocated(self.device) - self.before)

    def _new(self, shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def _sum_targets(self):
        """The means of the targets, and their sums and sums of squares around these, as [series, dimension]."""
        n_ts_y = len(self.Y_lib)  # of every draw
        self.mean = self._new((n_ts_y, self.e_y)).zero_()
        self.truth = self._new((2, n_ts_y, self.e_y), torch.float64).zero_()
        if self.predicting or self.metric not in ("corr", "neg_nrmse"):
            return
        step = max(1, self.allowance // (32 * self.n_q * self.e_y))
        for y0 in range(0, n_ts_y, step):
            part = slice(y0, y0 + step)
            self.mean[part] = self.Y_query[part].mean(1, dtype=torch.float64).float()
            rest = self.Y_query[part] - self.mean[part, None]
            self.truth[0, part] = rest.sum(1, dtype=torch.float64)
            self.truth[1, part] = rest.square_().sum(1, dtype=torch.float64)

    def _centre_library(self):
        """Predict around the targets' means, which keeps float32 rounding relative to their spread."""
        step = max(1, self.allowance // (16 * self.n_lib * self.e_y))
        for y0 in range(0, self.n_ts_y, step):
            part = self.Y_lib[y0:y0 + step]
            self.mean[y0:y0 + step] = part.nan_to_num(0.0, 0.0, 0.0).mean(1, dtype=torch.float64).float()

    def _plan_predictions(self, left, per_source, per_query, per_column, step):
        """
        How many of the `left` sources, of the queries and of the target columns
        to predict at once, from the bytes each of them takes.

        Results lead with the queries. So this takes as many sources as fit with
        a few queries, and then as many queries as fit: parts of the result that
        hold every source are copied to the CPU in one piece.
        """
        few = min(self.n_q, 256, max(16, 32768 // left))  # enough to keep the GPU busy
        pair = 12  # a prediction, as computed, as laid out for the result and on its way to the CPU
        columns = min(self.n_y, max(64, int(self.allowance / 3 / (per_column + pair * few))))
        rest = self.allowance - per_column * columns
        per_query += pair * columns
        sources = max(1, min(left, MAX_GRID, int(rest // (per_source + few * per_query))))
        queries = max(1, int((rest / sources - per_source) // per_query))
        return sources, min(self.n_q, queries if queries < step else queries // step * step), columns

    def _target_blocks(self, columns):
        """(first, last) series of blocks of at most `columns` target columns, but at least one series."""
        step = max(1, columns // self.e_y)
        return [(y0, min(self.n_ts_y, y0 + step)) for y0 in range(0, self.n_ts_y, step)]

    def _draws(self, x0, x1):
        """The draws that the sources [x0, x1) belong to."""
        return slice(x0 // self.per_draw, (x1 - 1) // self.per_draw + 1)

    def _by_draw(self, values, block, draws=slice(0, 1)):
        """The part of `values`, one for each series of every draw, for these draws and targets: [draw][series]..."""
        return values.view(self.n_draws, self.n_ts_y, *values.shape[1:])[draws, slice(*block)]

    def _by_time(self, Y, block, draws=slice(0, 1)):
        """A block of targets as [draw][time][series * E_y]."""
        part = self._by_draw(Y, block, draws).transpose(1, 2)
        return part.reshape(*part.shape[:2], -1)

    def _store(self, program, kept, block, x0, x1):
        """Score the sources [x0, x1) and a block of targets from what the kernels kept over all queries."""
        (y0, y1), rows = block, self.n_sizes * (x1 - x0)
        draws = self._draws(x0, x1)
        if self.keeps_all:
            scores = self._distance_correlations(kept, block, draws).T[None]  # the same for every dimension
        else:
            scores = self._new((self.out.shape[1], y1 - y0, rows))
            program.launch("finish", (-(-scores.numel() // 256),), 256,
                           kept, torch.stack([self._by_draw(part, block, draws) for part in self.truth]), scores,
                           len(kept), rows, y1 - y0, self.e_y, self.n_q, _SUMMED.index(self.metric),
                           x1 - x0, min(self.per_draw, x1 - x0))
        scores = scores.reshape(-1, y1 - y0, self.n_sizes, x1 - x0)
        self.out[:, :, y0:y1, x0:x1] = scores.permute(2, 0, 1, 3).float()

    def _store_predictions(self, predicted, q0, q1, block, x0, x1):
        """Put predictions of the queries [q0, q1), shaped (query, E_y, series, source), into the result."""
        y0, y1 = block
        predicted += self.mean[y0:y1].T[None, :, :, None]
        self.out[0, q0:q1, :, y0:y1, x0:x1] = predicted

    def _distance_correlations(self, predicted, block, draws):
        """
        Distance correlations as [row][series] from predictions [row][series * E_y][query] of one draw.

        Centring distances by row and column means and multiplying comes down to
        mean(a b) - 2 mean over rows of (row mean of a, row mean of b) + mean(a) mean(b).
        """
        n, n_ts_y = self.n_q, block[1] - block[0]
        truth = self._new((n_ts_y, self.e_y, self.row)).zero_()
        truth[..., :n] = self._by_draw(self.Y_query, block, draws)[0].mT
        predicted = predicted.view(-1, n_ts_y, self.e_y, self.row)
        pairs, parts = len(predicted) * n_ts_y, -(-n // 256)
        sums = self._new((parts, 6, pairs), torch.float64)
        load_program("dcorr.cu", D=self.e_y).launch(
            "dcorr", (pairs, parts), 64, predicted, truth, sums, pairs, n_ts_y, n)
        ab, A_B, A_A, B_B, A, B = sums.sum(0).view(6, -1, n_ts_y)

        def squares(Z):  # of all distances, added up
            total = Z[..., :n].sum(-1, dtype=torch.float64).square()
            return 2 * (n * Z[..., :n].square().sum(-1, dtype=torch.float64) - total).sum(-1)

        def centred(products, rows, a, b):
            return (products - 2 * rows / n + (a / n) * (b / n)) / n**2

        scale = centred(squares(predicted), A_A, A, A) * centred(squares(truth), B_B, B, B)
        return centred(ab, A_B, A, B) / (scale.clamp_min(0).sqrt() + 1e-8)
