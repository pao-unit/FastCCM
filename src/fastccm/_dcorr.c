/*
 * Distance correlation between predictions and targets.
 *
 * With a[i][j] and b[i][j] the distances between samples i and j, centring them
 * by row and column means and multiplying comes down to
 *
 *     mean(a b) - 2 mean over i of (a_i b_i) + mean(a) mean(b)
 *
 * for the row means a_i and b_i, so no table of distances is stored: that would
 * take samples x samples for every pair of source and target.
 *
 * No threading here. `run` handles a range of pairs without the GIL, and
 * utils/fused_scores.py hands disjoint ranges to a thread pool.
 */
#include "_kernel.h"

#define ROWS 128 /* samples whose distances to all others are added up together */
#define RUN 64   /* distances summed in float32 before moving to float64 */

/* The sum of a[i][j] b[i][j] over all i and j, and the row sums of a. p and t are [dim][stride], with at least
   ROWS - 1 readable values after the n samples. */
INLINE double products(const float *RESTRICT p, const float *RESTRICT t, Py_ssize_t n, Py_ssize_t stride,
                       Py_ssize_t dim, double *RESTRICT row) {
    double total = 0.0;
    Py_ssize_t i0, j0, i, j, e;
    for (i0 = 0; i0 < n; i0 += ROWS) {
        const Py_ssize_t m = n - i0 < ROWS ? n - i0 : ROWS;
        double sum_a[ROWS] = {0}, sum_ab[ROWS] = {0};
        for (j0 = 0; j0 < n; j0 += RUN) {
            const Py_ssize_t j1 = n - j0 < RUN ? n : j0 + RUN;
            float run_a[ROWS] = {0}, run_ab[ROWS] = {0};
            for (j = j0; j < j1; j++) {
                const float *RESTRICT pi = p + i0, *RESTRICT ti = t + i0;
                if (dim == 1) {
                    const float pj = p[j], tj = t[j];
                    for (i = 0; i < ROWS; i++) {
                        const float a = fabsf(pi[i] - pj), b = fabsf(ti[i] - tj);
                        run_a[i] += a;
                        run_ab[i] += a * b;
                    }
                } else {
                    float aa[ROWS] = {0}, bb[ROWS] = {0};
                    for (e = 0; e < dim; e++) {
                        const float *RESTRICT pe = pi + e * stride, *RESTRICT te = ti + e * stride;
                        const float pj = p[e * stride + j], tj = t[e * stride + j];
                        for (i = 0; i < ROWS; i++) {
                            const float a = pe[i] - pj, b = te[i] - tj;
                            aa[i] += a * a;
                            bb[i] += b * b;
                        }
                    }
                    for (i = 0; i < ROWS; i++) {
                        const float a = sqrtf(aa[i]), b = sqrtf(bb[i]);
                        run_a[i] += a;
                        run_ab[i] += a * b;
                    }
                }
            }
            for (i = 0; i < ROWS; i++) { sum_a[i] += run_a[i]; sum_ab[i] += run_ab[i]; }
        }
        for (i = 0; i < m; i++) { row[i0 + i] = sum_a[i]; total += sum_ab[i]; }
    }
    return total;
}

/* Copy one series out of [n][columns], and return the sum of its squared distances over all i and j. */
INLINE double gather(const float *RESTRICT from, Py_ssize_t columns, Py_ssize_t n, Py_ssize_t stride,
                     Py_ssize_t dim, float *RESTRICT to) {
    double squares = 0.0;
    Py_ssize_t i, e;
    for (e = 0; e < dim; e++) {
        double sum = 0.0, square = 0.0;
        for (i = 0; i < n; i++) {
            const float v = from[i * columns + e];
            to[e * stride + i] = v;
            sum += v;
            square += (double)v * v;
        }
        squares += 2.0 * ((double)n * square - sum * sum);
    }
    return squares;
}

INLINE double centred(double products, const double *RESTRICT a, const double *RESTRICT b, Py_ssize_t n) {
    double sum_a = 0.0, sum_b = 0.0, both = 0.0;
    const double s = (double)n;
    Py_ssize_t i;
    for (i = 0; i < n; i++) { sum_a += a[i]; sum_b += b[i]; both += a[i] * b[i]; }
    return (products - 2.0 * both / s + (sum_a / s) * (sum_b / s)) / (s * s);
}

typedef struct {
    Py_ssize_t n_p, n_query, n_ts, dim;
    const float *pred;  /* [n_p][n_query][n_ts][dim] */
    const float *truth; /* [n_query][n_ts][dim] */
    float *out;         /* [n_ts][n_p] */
} Job;

/* Pairs [k0, k1) in the order of `out`. Returns 0, or -1 if out of memory. */
INLINE int run_pairs(const Job *job, Py_ssize_t k0, Py_ssize_t k1) {
    const Py_ssize_t n = job->n_query, dim = job->dim, columns = job->n_ts * dim;
    const Py_ssize_t stride = (n + ROWS - 1) / ROWS * ROWS;
    float *p = calloc((size_t)(2 * stride * dim), sizeof(float)), *t = p + stride * dim;
    double *row_a = malloc((size_t)(2 * n) * sizeof(double)), *row_b = row_a + n;
    double var_b = 0.0;
    Py_ssize_t k, now = -1;
    if (!p || !row_a) { free(p); free(row_a); return -1; }
    for (k = k0; k < k1; k++) {
        const Py_ssize_t y = k / job->n_p, x = k % job->n_p;
        double squares, var_a, cov, scale;
        if (y != now) {
            now = y;
            squares = gather(job->truth + y * dim, columns, n, stride, dim, t);
            products(t, t, n, stride, dim, row_b);
            var_b = centred(squares, row_b, row_b, n);
        }
        squares = gather(job->pred + x * n * columns + y * dim, columns, n, stride, dim, p);
        cov = centred(products(p, t, n, stride, dim, row_a), row_a, row_b, n);
        var_a = centred(squares, row_a, row_a, n);
        scale = var_a * var_b;
        job->out[k] = (float)(cov / (sqrt(scale < 0.0 ? 0.0 : scale) + 1e-8));
    }
    free(p); free(row_a);
    return 0;
}

/* One build has to serve every x86-64 CPU, so pick the instruction set at run time. */
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx512f,avx2,fma")))
static int run_avx512(const Job *j, Py_ssize_t a, Py_ssize_t b) { return run_pairs(j, a, b); }
__attribute__((target("avx2,fma")))
static int run_avx2(const Job *j, Py_ssize_t a, Py_ssize_t b) { return run_pairs(j, a, b); }
static int run_base(const Job *j, Py_ssize_t a, Py_ssize_t b) { return run_pairs(j, a, b); }
static int dispatch(const Job *j, Py_ssize_t a, Py_ssize_t b) {
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return __builtin_cpu_supports("avx512f") ? run_avx512(j, a, b) : run_avx2(j, a, b);
    return run_base(j, a, b);
}
#else
static int dispatch(const Job *j, Py_ssize_t a, Py_ssize_t b) { return run_pairs(j, a, b); }
#endif

static PyObject *py_run(PyObject *self, PyObject *args) {
    Py_buffer v[3];
    Job job;
    Py_ssize_t k0, k1, i;
    int status = 0, ok;
    (void)self;
    if (!PyArg_ParseTuple(args, "y*y*w*(nnnn)(nn)", &v[0], &v[1], &v[2],
                          &job.n_p, &job.n_query, &job.n_ts, &job.dim, &k0, &k1))
        return NULL;
    ok = job.n_query > 0 && job.dim > 0 && 0 <= k0 && k0 <= k1 && k1 <= job.n_p * job.n_ts;
    ok &= v[0].len == job.n_p * job.n_query * job.n_ts * job.dim * 4;
    ok &= v[1].len == job.n_query * job.n_ts * job.dim * 4 && v[2].len == job.n_ts * job.n_p * 4;
    job.pred = v[0].buf; job.truth = v[1].buf; job.out = v[2].buf;
    if (ok) {
        Py_BEGIN_ALLOW_THREADS
        status = dispatch(&job, k0, k1);
        Py_END_ALLOW_THREADS
    }
    for (i = 0; i < 3; i++) PyBuffer_Release(&v[i]);
    if (!ok) { PyErr_SetString(PyExc_ValueError, "inconsistent kernel arguments"); return NULL; }
    if (status < 0) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"run", py_run, METH_VARARGS, "Distance correlations of a range of source and target pairs."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_dcorr", NULL, -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__dcorr(void) { return PyModule_Create(&module); }
