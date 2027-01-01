"""
What the simplex and the S-Map kernels share: compiled programs, and scoring
sources in batches that fit the GPU's memory.
"""
import math
from importlib.resources import files

import torch

from ..utils.runtime import format_bytes, is_oom_error
from .program import Program

_MIN_ALLOWANCE = 1 << 20  # not halved below this after failed allocations
MAX_GRID = 65535  # CUDA's limit on blocks along the second and third axis

_programs = {}


class KernelUnavailable(RuntimeError):
    """The kernels cannot be compiled or loaded on this machine."""


def load_program(file, **constants):
    """The kernels in `file`, compiled for these values of its constants, on the current device."""
    key = (file, torch.cuda.current_device(), *constants.items())
    program = _programs.get(key)
    if program is None:
        source = files(__package__).joinpath(file).read_text(encoding="utf-8")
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
    Fills `self.out`, whose last axis is the source, batch by batch.

    Next to the inputs, which FastCCM has loaded by then, a batch stays inside
    `self.allowance`, taken from `memory_budget_gb` and from what is free on the
    GPU. If an allocation fails all the same, because another program took the
    memory, the allowance is halved and work goes on where it stopped.

    Subclasses provide `_score_sources(x0)`, which scores as many sources from
    `x0` on as fit and returns where to go on.
    """

    def __init__(self, X_lib, X_query, Y_lib, Y_query, budget_bytes, sizes, logger):
        self.X_lib, self.X_query, self.Y_lib, self.Y_query = X_lib, X_query, Y_lib, Y_query
        self.device, self.logger = X_lib.device, logger
        self.n_x, self.n_lib, self.width = X_lib.shape
        self.n_q = X_query.shape[1]
        self.n_ts_y, _, self.e_y = Y_lib.shape
        self.n_y = self.n_ts_y * self.e_y
        self.failed = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.columns_kept = {}  # the target columns, when one block holds them all

        # The inputs are there either way, so a budget they already fill still
        # leaves a quarter of itself for the work, as in the PyTorch path.
        inputs = sum(t.numel() * t.element_size() for t in (X_lib, X_query, Y_lib, Y_query))
        allowance = max(0.9 * budget_bytes - inputs, budget_bytes / 4)
        self.allowance = int(min(allowance, 0.8 * free_bytes(self.device, allowance / 0.8)))
        shape = (*sizes, self.e_y, self.n_ts_y, self.n_x)
        if 4 * math.prod(shape) <= self.allowance / 2:
            self.out = self._new(shape)
            self.allowance -= 4 * math.prod(shape)
        else:
            self.out = torch.empty(shape)

    def run(self):
        """The scores, or None if some query had no usable neighbor. Large results are on the CPU."""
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

    def _target_blocks(self, columns):
        """(first, last) target dimension and (first, last) series of blocks of at most `columns` columns."""
        if self.n_ts_y <= columns:
            step = columns // self.n_ts_y
            return [(e, min(self.e_y, e + step), 0, self.n_ts_y) for e in range(0, self.e_y, step)]
        return [(e, e + 1, y, min(self.n_ts_y, y + columns))
                for e in range(self.e_y) for y in range(0, self.n_ts_y, columns)]
