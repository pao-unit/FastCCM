/* What the CPU kernels share. */
#ifndef FASTCCM_KERNEL_H
#define FASTCCM_KERNEL_H
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define RESTRICT __restrict
#define INLINE static __forceinline
#else
#define RESTRICT restrict
#define INLINE static inline __attribute__((always_inline))
#endif

/* What a kernel keeps of its predictions, which depends on the metric: see KERNEL_KEEPS in utils/metrics.py. */
enum { CORRELATION, SQUARED_ERROR, ABSOLUTE_ERROR, PREDICTIONS };
#define MAX_SUMS 3

INLINE int sums_kept(int keep) { return keep == CORRELATION ? 3 : 1; }

/* Add one query's predictions of n targets to the sums of its metric, which lie `next` apart. */
INLINE void add_scores(int keep, const float *RESTRICT pred, const float *RESTRICT truth, Py_ssize_t n,
                       float *sums, Py_ssize_t next) {
    Py_ssize_t t;
    if (keep == CORRELATION) {
        float *RESTRICT a = sums, *RESTRICT aa = sums + next, *RESTRICT ab = sums + 2 * next;
        for (t = 0; t < n; t++) { const float v = pred[t]; a[t] += v; aa[t] += v * v; ab[t] += v * truth[t]; }
    } else if (keep == SQUARED_ERROR) {
        float *RESTRICT e = sums;
        for (t = 0; t < n; t++) { const float v = pred[t] - truth[t]; e[t] += v * v; }
    } else {
        float *RESTRICT e = sums;
        for (t = 0; t < n; t++) e[t] += fabsf(pred[t] - truth[t]);
    }
}
#endif
