# FastCCM

Fast pairwise Convergent Cross Mapping in PyTorch.

FastCCM computes exact CCM scores equivalent to `pyEDM>=2.3.2`.

## Features

- Pairwise CCM and pairwise S-Map.
- Separate source and target sets.
- Vectorized `E`, `tau`, `tp` search and convergence testing.
- Blocked execution, auto batching, and memmap output for large matrices.
- Compiled CPU and CUDA kernels for float32 simplex correlation scores, with PyTorch as the fallback.

## Performance

Average runtime over three runs. All inputs use `float32`.

### Apple M2 16GB CPU, 8 threads

"PyTorch" is the simplex path that `backend="torch"` selects. S-Map always uses
PyTorch. The memory budget is 2GB, and 4GB for the flat arrays: larger ones made
this machine swap.

#### CCM matrices

Simplex and S-Map timings with `E=5` and `exclusion_window=5`.

| Condition | Simplex (s) | Simplex, PyTorch (s) | S-Map (s) |
|---|---:|---:|---:|
| 100x100, T=1000 | 0.034857 | 0.109752 | 0.989429 |
| 200x200, T=1000 | 0.076505 | 0.304579 | 2.514894 |
| 800x800, T=500 | 0.165802 | 1.278443 | 8.798626 |
| 100x100, T=8000 | 1.073119 | 2.778812 | 33.027999 |

#### Flat arrays

Simplex timings with `E=5` and `exclusion_window=5`.

| Sources | Targets | T | Simplex (s) | Simplex, PyTorch (s) |
|---:|---:|---:|---:|---:|
| 1000 | 1 | 1000 | 0.340160 | 0.661596 |
| 5000 | 1 | 1000 | 1.709807 | 3.375876 |
| 20000 | 1 | 1000 | 7.560214 | 15.949553 |
| 20000 | 1 | 2000 | 19.982679 | 65.050155 |
| 1 | 1000 | 1000 | 0.016547 | 0.023005 |
| 1 | 5000 | 1000 | 0.075851 | 0.105237 |
| 1 | 20000 | 1000 | 0.333413 | 0.424129 |
| 1 | 20000 | 2000 | 0.674621 | 0.753461 |

#### Single time series

Simplex and S-Map self-prediction timings with `E=20` and
`exclusion_window=10`. On Apple silicon, FastCCM uses PyTorch by default for
embeddings this wide (over 14 dimensions) with 2000 or more library points, so
only the first row uses the kernel.

| Condition | Simplex (s) | Simplex, PyTorch (s) | S-Map (s) |
|---|---:|---:|---:|
| T=2000 | 0.003711 | 0.005739 | 0.015617 |
| T=8000 | 0.034388 | 0.035062 | 0.210910 |
| T=32000 | 0.400409 | 0.412743 | 3.410963 |
| T=128000 | 7.158160 | 7.241219 | 56.602423 |

### AMD EPYC 9654 CPU, 10 threads

The conditions are those of the tables above, with a 10GB memory budget for the
matrices and single series and 16GB for the flat arrays.

#### CCM matrices

| Condition | Simplex (s) | Simplex, PyTorch (s) |
|---|---:|---:|
| 100x100, T=1000 | 0.035403 | 0.082379 |
| 200x200, T=1000 | 0.076188 | 0.219948 |
| 800x800, T=500 | 0.141101 | 0.910452 |
| 100x100, T=8000 | 0.612447 | 3.314841 |

#### Flat arrays

| Sources | Targets | T | Simplex (s) | Simplex, PyTorch (s) |
|---:|---:|---:|---:|---:|
| 1000 | 1 | 1000 | 0.292871 | 0.612493 |
| 5000 | 1 | 1000 | 1.390277 | 3.222724 |
| 20000 | 1 | 1000 | 4.758894 | 17.131593 |
| 20000 | 1 | 2000 | 12.626128 | 36.065544 |
| 1 | 1000 | 1000 | 0.008826 | 0.018358 |
| 1 | 5000 | 1000 | 0.049637 | 0.088136 |
| 1 | 20000 | 1000 | 0.204226 | 0.346422 |
| 1 | 20000 | 2000 | 0.443903 | 0.492463 |

#### Single time series

| Condition | Simplex (s) | Simplex, PyTorch (s) |
|---|---:|---:|
| T=2000 | 0.005730 | 0.005347 |
| T=8000 | 0.035974 | 0.033382 |
| T=32000 | 0.315290 | 0.486361 |
| T=128000 | 2.256595 | 9.029148 |

### NVIDIA H100 PCIe GPU

The conditions and memory budgets are those of the EPYC tables.

#### CCM matrices

| Condition | Simplex (s) | Simplex, PyTorch (s) | S-Map (s) |
|---|---:|---:|---:|
| 100x100, T=1000 | 0.002290 | 0.007262 | 0.016567 |
| 200x200, T=1000 | 0.003175 | 0.013452 | 0.046892 |
| 800x800, T=500 | 0.006814 | 0.036410 | 0.204154 |
| 100x100, T=8000 | 0.011955 | 0.098313 | 0.729681 |

#### Large matrices

Simplex timings with `E=5`, `exclusion_window=0`, and the default 1GB memory
budget. Best of three runs, including the construction of the embeddings.

| Condition | Time (s) | Peak GPU memory (GB) |
|---|---:|---:|
| 20000x20000, T=4000 | 14.11 | 6.4 |
| 40000x40000, T=1000 | 11.87 | 3.2 |
| 80000x80000, T=200 | 11.62 | 1.3 |

#### Flat arrays

| Sources | Targets | T | Simplex (s) | Simplex, PyTorch (s) |
|---:|---:|---:|---:|---:|
| 1000 | 1 | 1000 | 0.007774 | 0.045923 |
| 5000 | 1 | 1000 | 0.038218 | 0.246291 |
| 20000 | 1 | 1000 | 0.147292 | 0.981447 |
| 20000 | 1 | 2000 | 0.299360 | 2.727333 |
| 1 | 1000 | 1000 | 0.003036 | 0.003378 |
| 1 | 5000 | 1000 | 0.010892 | 0.010948 |
| 1 | 20000 | 1000 | 0.042790 | 0.041618 |
| 1 | 20000 | 2000 | 0.058953 | 0.059598 |

#### Single time series

| Condition | Simplex (s) | Simplex, PyTorch (s) | S-Map (s) |
|---|---:|---:|---:|
| T=2000 | 0.001543 | 0.001995 | 0.001929 |
| T=8000 | 0.001842 | 0.003351 | 0.007024 |
| T=32000 | 0.008029 | 0.013654 | 0.082029 |
| T=128000 | 0.073357 | 0.136928 | 1.342956 |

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

`score_matrix` computes float32 simplex correlations in a compiled kernel on the
CPU and on CUDA devices. All other calls use PyTorch, as does every call when
the kernel is not available. Pass `backend="torch"` or `backend="fused"` to
choose explicitly.

- **CPU:** installing from source compiles the kernel when a C compiler is
  available. Without one, the install still succeeds.
- **CUDA:** the kernels are compiled on first use, which typically takes under
  two seconds and needs no CUDA toolkit. The result is stored in
  `~/.cache/fastccm` (or `FASTCCM_CACHE_DIR`) for later runs. The kernels split
  the work to fit `memory_budget_gb` and the free GPU memory.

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

### 4. Run larger jobs in blocks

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
