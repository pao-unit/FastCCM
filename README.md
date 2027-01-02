# FastCCM

Fast pairwise Convergent Cross Mapping in PyTorch.

FastCCM computes exact CCM scores equivalent to `pyEDM>=2.3.2`.

## Features

- Pairwise CCM and pairwise S-Map.
- Separate source and target sets.
- Vectorized `E`, `tau`, `tp` search and convergence testing.
- Blocked execution, auto batching, and memmap output for large matrices.
- Compiled CPU and CUDA kernels for float32 simplex and S-Map, with PyTorch as the fallback.

## Performance

Average runtime over three runs. All inputs are random noise in `float32`. Simplex
is faster for long series with more structure, see `neighbor_search` under
[Compiled kernels](#compiled-kernels).

### Apple M2 16GB CPU, 8 threads

"PyTorch" is the path that `backend="torch"` selects. The memory budget is 2GB,
and 4GB for the flat arrays: larger ones made this machine swap.

#### CCM matrices

Simplex and S-Map timings with `E=5` and `exclusion_window=5`.

| Condition | Simplex (s) | Simplex, PyTorch (s) | S-Map (s) | S-Map, PyTorch (s) |
|---|---:|---:|---:|---:|
| 100x100, T=1000 | 0.028848 | 0.109752 | 0.070349 | 0.989429 |
| 200x200, T=1000 | 0.057133 | 0.304579 | 0.162497 | 2.514894 |
| 800x800, T=500 | 0.151542 | 1.278443 | 0.330491 | 8.798626 |
| 100x100, T=8000 | 0.296318 | 2.778812 | 5.809742 | 33.027999 |

#### Flat arrays

Simplex timings with `E=5` and `exclusion_window=5`.

| Sources | Targets | T | Simplex (s) | Simplex, PyTorch (s) |
|---:|---:|---:|---:|---:|
| 1000 | 1 | 1000 | 0.276245 | 0.661596 |
| 5000 | 1 | 1000 | 1.431596 | 3.375876 |
| 20000 | 1 | 1000 | 5.895341 | 15.949553 |
| 20000 | 1 | 2000 | 12.201437 | 65.050155 |
| 1 | 1000 | 1000 | 0.014542 | 0.023005 |
| 1 | 5000 | 1000 | 0.070802 | 0.105237 |
| 1 | 20000 | 1000 | 0.313562 | 0.424129 |
| 1 | 20000 | 2000 | 0.673161 | 0.753461 |

#### Single time series

Simplex and S-Map self-prediction timings with `E=20` and
`exclusion_window=10`. The simplex columns average 3 to 60 runs from one session.
On Apple silicon, simplex uses PyTorch by default for embeddings of more than 25
dimensions with 5000 or more library points, where it is faster than the kernel.

| Condition | Simplex (s) | Simplex, PyTorch (s) | S-Map (s) | S-Map, PyTorch (s) |
|---|---:|---:|---:|---:|
| T=2000 | 0.004406 | 0.006045 | 0.008511 | 0.015617 |
| T=8000 | 0.036399 | 0.038137 | 0.092184 | 0.210910 |
| T=32000 | 0.372246 | 0.427780 | 1.634865 | 3.410963 |
| T=128000 | 6.233242 | 6.492920 | 31.641426 | 56.602423 |

See the full [CPU](scripts/README_CPU.md) and [GPU](scripts/README_GPU.md)
benchmark reports for settings, ranges, and CPU-utilization results.

## Installation

**Requirements:** Python >= 3.9, pip.

**CPU-only**

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install fastccm
```

**CUDA 12.6**

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
pip install fastccm
```

**macOS (CPU / MPS)**

```bash
pip install torch==2.10.0
pip install fastccm
```

### Compiled kernels

`score_matrix` and `predict_matrix` compute float32 simplex and S-Map in compiled
kernels on the CPU and on CUDA devices, for every metric. All other calls use
PyTorch, as does every call when the kernel is not available. Pass
`backend="torch"` or `backend="fused"` to choose explicitly. For
`metric="dcorr"` the kernels store no tables of distances, so it also works for
large matrices and long series.
`find_optimal_embedding_params` uses the same kernels for float32 simplex.

- **CPU:** installing from source compiles the kernels when a C compiler is
  available. Without one, the install still succeeds. The S-Map kernel needs GCC
  or Clang, so on Windows S-Map uses PyTorch.
- **CUDA:** the kernels are compiled on first use, which typically takes under
  two seconds and needs no CUDA toolkit. The result is stored in
  `~/.cache/fastccm` (or `FASTCCM_CACHE_DIR`) for later runs. The kernels split
  the work to fit `memory_budget_gb` (1 by default) and the free GPU memory. With
  thousands of series, a larger budget such as 8 is faster.

For simplex, `convergence_test` scores many random libraries in one job. It is
fastest with a `seed`, where all library sizes of a trial share one search.

For simplex, `neighbor_search` chooses how neighbors are found, on the CPU and on
CUDA. The result is the same either way.

- `"auto"` (default) searches a k-d tree where that is likely faster: on the CPU
  from 512 library points on, and on CUDA for long series, from about 8,000 points
  with 100 sources or 30,000 with one. It goes back to comparing all points where
  the tree rules out too few of them, as for wide embeddings of noise.
- `"tree"` always uses the tree. On CUDA, a library whose tree does not fit the
  memory is still compared in full.
- `"scan"` always compares every query with the whole library, so its time does
  not depend on the data.

## Input format

FastCCM expects lists of 2D arrays.

- `X_emb`: source embeddings with shape `(T, E)`.
- `Y_emb`: target embeddings with shape `(T, E_y)`, or `(T, 1)` for scalar targets.
- Different lengths are end-aligned automatically.

## Examples

### 1. Generate data and find optimal `E` / `tau`

```python
import numpy as np
from fastccm import PairwiseCCM, Functions, Visualizer, utils
from fastccm.data import get_truncated_rossler_lorenz_rand

system = get_truncated_rossler_lorenz_rand(
    tmax=200,
    n_steps=4000,
    C=2,
    seed=0,
)

funcs = Functions(device="cpu", memory_budget_gb=2.0, verbose=0)
viz = Visualizer()

searches = [
    funcs.find_optimal_embedding_params(
        system[:, i],
        sample_size=400,
        exclusion_window=500,
        E_range=np.arange(1, 20),
        tau_range=np.arange(1, 20),
        tp_range=np.arange(1, 100, 10),
        seed=i,
        subtract_global=False,   # Subtract global linear model fit. Set to True to select E and tau 
                                 # based on the Simplex Projection without autoregression
    )
    for i in range(system.shape[1])
]

opt_E = [res["optimal_E"] for res in searches]
opt_tau = [res["optimal_tau"] for res in searches]

print(opt_E)
print(opt_tau)

viz.visualize_optimal_e_tau(searches[3])
```

### 2. Build a pairwise CCM matrix with the selected embeddings

```python
X_emb = utils.embed(system, E=opt_E, tau=opt_tau)
Y_emb = system.T[:, :, None]
ccm = PairwiseCCM(device="cpu", memory_budget_gb=2.0, verbose=0)

scores = ccm.score_matrix(
    X_emb=X_emb,
    Y_emb=Y_emb,
    library_size="auto",
    sample_size="auto",
    exclusion_window=20,
    method="simplex",
    seed=0,
)

ccm_matrix = scores[0]  # Y is scalar, so output shape is (1, n_Y, n_X)
print(ccm_matrix.shape)  # (6, 6)
print(ccm_matrix)
```

### 3. Run a convergence test

```python
x_idx = 1
y_idx = 3

X_pair = [utils.embed(system[:, x_idx], E=opt_E[x_idx], tau=opt_tau[x_idx])[0]]
Y_pair = [utils.embed(system[:, y_idx], E=opt_E[y_idx], tau=opt_tau[y_idx])[0]]

conv = funcs.convergence_test(
    X_emb=X_pair,
    Y_emb=Y_pair,
    library_sizes=[100, 200, 400, 800, 1600],
    sample_size="auto",
    exclusion_window=20,
    method="simplex",
    trials=10,
    seed=0,
)

print(conv["library_sizes"])
print(conv["X_to_Y"].shape)  # (n_sizes, trials, E_y, n_Y, n_X)

viz.plot_convergence_test(conv)
```

### 4. Test scores against surrogates

```python
test = funcs.surrogate_test(
    X_emb=X_emb,
    Y_emb=Y_emb,
    n_surrogates=1000,
    conv_library_size=100,  # also test the convergence from libraries of 100 points
    exclusion_window=20,
    seed=0,
)

print(test["p"][0])       # p-values of the scores, shape (n_Y, n_X)
print(test["p_conv"][0])  # p-values of their convergence
```

The surrogates are random-phase (Ebisuzaki) surrogates of every target column. For
float32 simplex on CUDA they are made, scored and counted on the GPU.

### 5. Run larger jobs in blocks

```python
import numpy as np

rng = np.random.default_rng(0)

X_emb = rng.uniform(0.0, 1.0, size=(50_000, 1000, 5)).astype(np.float32)
Y_emb = rng.uniform(0.0, 1.0, size=(50_000, 1000, 1)).astype(np.float32)

funcs = Functions(device="cpu", memory_budget_gb=2.0, verbose=1)

scores_mm = funcs.score_matrix_blocked(
    X_emb=X_emb,
    Y_emb=Y_emb,
    x_block=100,
    y_block=50_000,
    library_size="auto",
    sample_size="auto",
    exclusion_window=20,
    method="simplex",
    seed=0,
    out_path="ccm_scores.dat",
)

print(type(scores_mm))
print(scores_mm.shape)
```

## Related files

- `notebooks/CCM results comparison.ipynb`
- `scripts/README_CPU.md`
- `scripts/README_GPU.md`
- `scripts/benchmark_performance.py`
- `scripts/benchmark_flat_arrays.py`
- `scripts/benchmark_single_series_self_prediction.py`
