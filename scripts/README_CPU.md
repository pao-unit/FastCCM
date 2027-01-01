# CPU Benchmark Reports

Latest benchmark snapshots written directly by the scripts in this folder.
Measured on an Apple M2 with 16GB of memory.

<!-- benchmark-report:matrix-performance start -->
## Matrix Performance

Source: `benchmark_performance.py`

Settings:
- `device`: `cpu`
- `dtype`: `float32`
- `method`: `simplex`
- `tp`: `0`
- `exclusion_window`: `5`
- `library_size`: `all points`
- `sample_size`: `all points`
- `batch_size`: `auto`
- `memory_budget_gb`: `2.0`
- `xtwx_precompute`: `True`
- `xtwy_precompute`: `False`
- `attempts`: `3`
- `warmups`: `1`
- `matrix_time_pairs`: `[(100, 1000), (200, 1000), (800, 500), (100, 8000)]`
- `x_embedding_dim`: `5`
- `torch_num_threads`: `8`
- `torch_num_interop_threads`: `1`

Results:

| matrix_size | ts_length | ex | ey | library_size | sample_size | exclusion_window | attempts | avg_sec | min_sec | max_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 0.028848 | 0.028499 | 0.029364 |
| 200 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 0.057133 | 0.054786 | 0.058366 |
| 800 | 500 | 5 | 1 | 500 | 500 | 5 | 3 | 0.151542 | 0.149192 | 0.155002 |
| 100 | 8000 | 5 | 1 | 8000 | 8000 | 5 | 3 | 0.296318 | 0.286852 | 0.309691 |
<!-- benchmark-report:matrix-performance end -->

<!-- benchmark-report:single-series start -->
## Single-Series Self-Prediction

Source: `benchmark_single_series_self_prediction.py`

Settings:
- `scenario`: `single-series self-prediction`
- `device`: `cpu`
- `dtype`: `float32`
- `method`: `smap`
- `E`: `20`
- `tau`: `1`
- `tp`: `1`
- `exclusion_window`: `10`
- `library_size`: `all valid points`
- `sample_size`: `all valid points`
- `batch_size`: `auto`
- `memory_budget_gb`: `2.0`
- `xtwx_precompute`: `True`
- `xtwy_precompute`: `True`
- `attempts`: `3`
- `warmups`: `1`
- `lengths`: `[2000, 8000, 32000, 128000]`
- `torch_num_threads`: `8`
- `torch_num_interop_threads`: `1`

Results:

| length | embedded_length | library_size | sample_size | exclusion_window | attempts | avg_sec | min_sec | max_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2000 | 1981 | 1980 | 1980 | 10 | 3 | 0.008511 | 0.007679 | 0.009725 |
| 8000 | 7981 | 7980 | 7980 | 10 | 3 | 0.092184 | 0.091586 | 0.093043 |
| 32000 | 31981 | 31980 | 31980 | 10 | 3 | 1.634865 | 1.589010 | 1.692663 |
| 128000 | 127981 | 127980 | 127980 | 10 | 3 | 31.641426 | 30.515414 | 33.735255 |
<!-- benchmark-report:single-series end -->

<!-- benchmark-report:cpu-usage start -->
## CPU Usage

Source: `benchmark_cpu_usage.py`

Settings:
- `scenario`: `cpu_usage`
- `device`: `cpu`
- `dtype`: `float32`
- `method`: `simplex`
- `tp`: `0`
- `exclusion_window`: `5`
- `library_size`: `all points`
- `sample_size`: `all points`
- `batch_size`: `auto`
- `memory_budget_gb`: `2.0`
- `xtwx_precompute`: `True`
- `xtwy_precompute`: `False`
- `attempts`: `1`
- `benchmark_cases`: `[(50, 50, 500), (50, 50, 1000), (50, 50, 4000), (50, 50, 8000), (100, 100, 500), (100, 100, 1000), (100, 100, 4000), (100, 100, 8000), (200, 200, 500), (200, 200, 1000), (200, 200, 4000), (200, 200, 8000), (400, 400, 500), (400, 400, 1000), (400, 400, 4000), (400, 400, 8000), (800, 800, 500), (800, 800, 1000), (800, 800, 4000), (800, 800, 8000)]`
- `x_embedding_dim`: `5`
- `torch_num_threads`: `8`
- `torch_num_interop_threads`: `1`
- `cpu_pct_note`: `process CPU usage, can exceed 100% when multiple CPU cores are busy`

Results:

| n_x | n_y | ts_length | ex | ey | library_size | sample_size | exclusion_window | attempts | avg_sec | min_sec | max_sec | avg_cpu_sec | min_cpu_sec | max_cpu_sec | avg_cpu_pct | min_cpu_pct | max_cpu_pct | avg_cpu_cores |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 50 | 500 | 5 | 1 | 500 | 500 | 5 | 1 | 0.007296 | 0.007296 | 0.007296 | 0.033954 | 0.033954 | 0.033954 | 465.39 | 465.39 | 465.39 | 4.65 |
| 50 | 50 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 1 | 0.015642 | 0.015642 | 0.015642 | 0.089671 | 0.089671 | 0.089671 | 573.26 | 573.26 | 573.26 | 5.73 |
| 50 | 50 | 4000 | 5 | 1 | 4000 | 4000 | 5 | 1 | 0.128782 | 0.128782 | 0.128782 | 0.771861 | 0.771861 | 0.771861 | 599.35 | 599.35 | 599.35 | 5.99 |
| 50 | 50 | 8000 | 5 | 1 | 8000 | 8000 | 5 | 1 | 0.474834 | 0.474834 | 0.474834 | 2.785497 | 2.785497 | 2.785497 | 586.63 | 586.63 | 586.63 | 5.87 |
| 100 | 100 | 500 | 5 | 1 | 500 | 500 | 5 | 1 | 0.014127 | 0.014127 | 0.014127 | 0.069788 | 0.069788 | 0.069788 | 494.00 | 494.00 | 494.00 | 4.94 |
| 100 | 100 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 1 | 0.034562 | 0.034562 | 0.034562 | 0.189754 | 0.189754 | 0.189754 | 549.03 | 549.03 | 549.03 | 5.49 |
| 100 | 100 | 4000 | 5 | 1 | 4000 | 4000 | 5 | 1 | 0.269263 | 0.269263 | 0.269263 | 1.604952 | 1.604952 | 1.604952 | 596.05 | 596.05 | 596.05 | 5.96 |
| 100 | 100 | 8000 | 5 | 1 | 8000 | 8000 | 5 | 1 | 0.938463 | 0.938463 | 0.938463 | 5.714060 | 5.714060 | 5.714060 | 608.87 | 608.87 | 608.87 | 6.09 |
| 200 | 200 | 500 | 5 | 1 | 500 | 500 | 5 | 1 | 0.028263 | 0.028263 | 0.028263 | 0.148559 | 0.148559 | 0.148559 | 525.64 | 525.64 | 525.64 | 5.26 |
| 200 | 200 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 1 | 0.068197 | 0.068197 | 0.068197 | 0.390725 | 0.390725 | 0.390725 | 572.94 | 572.94 | 572.94 | 5.73 |
| 200 | 200 | 4000 | 5 | 1 | 4000 | 4000 | 5 | 1 | 0.537007 | 0.537007 | 0.537007 | 3.378587 | 3.378587 | 3.378587 | 629.15 | 629.15 | 629.15 | 6.29 |
| 200 | 200 | 8000 | 5 | 1 | 8000 | 8000 | 5 | 1 | 1.889362 | 1.889362 | 1.889362 | 11.869680 | 11.869680 | 11.869680 | 628.24 | 628.24 | 628.24 | 6.28 |
| 400 | 400 | 500 | 5 | 1 | 500 | 500 | 5 | 1 | 0.065461 | 0.065461 | 0.065461 | 0.326149 | 0.326149 | 0.326149 | 498.24 | 498.24 | 498.24 | 4.98 |
| 400 | 400 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 1 | 0.161475 | 0.161475 | 0.161475 | 0.872948 | 0.872948 | 0.872948 | 540.61 | 540.61 | 540.61 | 5.41 |
| 400 | 400 | 4000 | 5 | 1 | 4000 | 4000 | 5 | 1 | 1.167635 | 1.167635 | 1.167635 | 7.076857 | 7.076857 | 7.076857 | 606.08 | 606.08 | 606.08 | 6.06 |
| 400 | 400 | 8000 | 5 | 1 | 8000 | 8000 | 5 | 1 | 3.943604 | 3.943604 | 3.943604 | 25.582169 | 25.582169 | 25.582169 | 648.70 | 648.70 | 648.70 | 6.49 |
| 800 | 800 | 500 | 5 | 1 | 500 | 500 | 5 | 1 | 0.185467 | 0.185467 | 0.185467 | 0.886751 | 0.886751 | 0.886751 | 478.12 | 478.12 | 478.12 | 4.78 |
| 800 | 800 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 1 | 0.428451 | 0.428451 | 0.428451 | 2.201490 | 2.201490 | 2.201490 | 513.82 | 513.82 | 513.82 | 5.14 |
| 800 | 800 | 4000 | 5 | 1 | 4000 | 4000 | 5 | 1 | 2.809050 | 2.809050 | 2.809050 | 17.043360 | 17.043360 | 17.043360 | 606.73 | 606.73 | 606.73 | 6.07 |
| 800 | 800 | 8000 | 5 | 1 | 8000 | 8000 | 5 | 1 | 10.022768 | 10.022768 | 10.022768 | 58.802426 | 58.802426 | 58.802426 | 586.69 | 586.69 | 586.69 | 5.87 |
<!-- benchmark-report:cpu-usage end -->

<!-- benchmark-report:flat-arrays start -->
## Flat Arrays

Source: `benchmark_flat_arrays.py`

Settings:
- `scenario`: `flat_arrays`
- `device`: `cpu`
- `dtype`: `float32`
- `method`: `simplex`
- `tp`: `0`
- `exclusion_window`: `5`
- `library_size`: `all points`
- `sample_size`: `all points`
- `batch_size`: `auto`
- `memory_budget_gb`: `4.0`
- `xtwx_precompute`: `True`
- `xtwy_precompute`: `False`
- `attempts`: `3`
- `warmups`: `1`
- `benchmark_cases`: `[(1000, 1, 1000), (5000, 1, 1000), (20000, 1, 1000), (20000, 1, 2000), (1, 1000, 1000), (1, 5000, 1000), (1, 20000, 1000), (1, 20000, 2000)]`
- `x_embedding_dim`: `5`
- `torch_num_threads`: `8`
- `torch_num_interop_threads`: `1`

Results:

| n_x | n_y | ts_length | ex | ey | library_size | sample_size | exclusion_window | attempts | avg_sec | min_sec | max_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 1 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 0.276245 | 0.229192 | 0.345716 |
| 5000 | 1 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 1.431596 | 1.404613 | 1.454595 |
| 20000 | 1 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 5.895341 | 5.606384 | 6.431653 |
| 20000 | 1 | 2000 | 5 | 1 | 2000 | 2000 | 5 | 3 | 12.201437 | 11.287065 | 13.102811 |
| 1 | 1000 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 0.014542 | 0.014414 | 0.014717 |
| 1 | 5000 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 0.070802 | 0.070181 | 0.071837 |
| 1 | 20000 | 1000 | 5 | 1 | 1000 | 1000 | 5 | 3 | 0.313562 | 0.312961 | 0.314572 |
| 1 | 20000 | 2000 | 5 | 1 | 2000 | 2000 | 5 | 3 | 0.673161 | 0.665567 | 0.681463 |
<!-- benchmark-report:flat-arrays end -->
