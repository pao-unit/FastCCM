/*
 * Simplex cross mapping scored by correlation, one query at a time.
 *
 * For each source and query: squared distances to the library, the k nearest
 * columns, exponential weights, the weighted average of every target, and the
 * running sums the correlation needs. Nothing of size queries x library or
 * queries x targets is ever stored, so the work stays in cache.
 *
 * Several library sizes are scored in one scan when they are nested prefixes of
 * one library: the running k nearest are read off as the scan passes each size.
 *
 * No threading here. `run` handles a block of sources and queries without the
 * GIL, and utils/fused_simplex.py hands disjoint blocks to a thread pool.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define RESTRICT __restrict
#define INLINE static __forceinline
#else
#define RESTRICT restrict
#define INLINE static inline __attribute__((always_inline))
#endif

#define QUERY_BLOCK 256 /* queries summed in float32 before moving to float64 */
#define DIST_BLOCK 1024 /* library columns per distance block (fits L1) */
#define TARGET_BLOCK 512
#define SCAN 32

typedef struct {
    Py_ssize_t n_x, e_max, n_lib, n_query, n_y, n_sizes, k_max, exclusion;
    const float *x_lib;    /* [n_x][e_max][n_lib] */
    const float *x_query;  /* [n_x][n_query][e_max] */
    const float *y_lib;    /* [n_lib][n_y] */
    const float *y_query;  /* [n_query][n_y] */
    const long long *dims, *nbrs, *sizes, *lib_time, *query_time;
    double *sum_a, *sum_aa, *sum_ab; /* [n_sizes][n_x][n_y] */
} Job;

INLINE void distances(const float *RESTRICT lib, Py_ssize_t stride, const float *RESTRICT q,
                      Py_ssize_t dim, Py_ssize_t m, float *RESTRICT d) {
    Py_ssize_t e = 0, j;
    for (j = 0; j < m; j++) d[j] = 0.0f;
    for (; e + 4 <= dim; e += 4) {
        const float *RESTRICT l0 = lib + e * stride, *RESTRICT l1 = l0 + stride;
        const float *RESTRICT l2 = l1 + stride, *RESTRICT l3 = l2 + stride;
        const float q0 = q[e], q1 = q[e + 1], q2 = q[e + 2], q3 = q[e + 3];
        for (j = 0; j < m; j++) {
            const float a = l0[j] - q0, b = l1[j] - q1, c = l2[j] - q2, f = l3[j] - q3;
            d[j] += a * a + b * b + c * c + f * f;
        }
    }
    for (; e < dim; e++) {
        const float *RESTRICT l0 = lib + e * stride;
        const float q0 = q[e];
        for (j = 0; j < m; j++) { const float a = l0[j] - q0; d[j] += a * a; }
    }
}

/* Merge d[0..m) into the ascending running k nearest. NaN never enters. */
INLINE void select_nearest(const float *RESTRICT d, Py_ssize_t m, Py_ssize_t base,
                           const long long *lib_time, long long query_time, long long exclusion,
                           Py_ssize_t k, float *RESTRICT best, Py_ssize_t *RESTRICT where) {
    Py_ssize_t j, t;
    for (j = 0; j < m; j += SCAN) {
        const Py_ssize_t n = m - j < SCAN ? m - j : SCAN;
        const float bar = best[k - 1];
        int any = 0;
        if (n == SCAN) { for (t = 0; t < SCAN; t++) any |= d[j + t] < bar; } else any = 1;
        if (!any) continue;
        for (t = 0; t < n; t++) {
            const float v = d[j + t];
            Py_ssize_t p;
            long long lag;
            if (!(v < best[k - 1])) continue;
            lag = lib_time[base + j + t] - query_time;
            if (lag <= exclusion && -lag <= exclusion) continue;
            for (p = k - 1; p > 0 && best[p - 1] > v; p--) { best[p] = best[p - 1]; where[p] = where[p - 1]; }
            best[p] = v;
            where[p] = base + j + t;
        }
    }
}

/* Predict one block of targets and add it to the running sums. */
INLINE void accumulate(const Job *job, const float *w, const Py_ssize_t *where, Py_ssize_t k,
                       const float *RESTRICT truth, Py_ssize_t y0, Py_ssize_t m, float *RESTRICT acc) {
    const float *y = job->y_lib + y0;
    const Py_ssize_t n_y = job->n_y;
    float *RESTRICT a = acc + y0, *RESTRICT aa = a + n_y, *RESTRICT ab = aa + n_y;
    float pred[TARGET_BLOCK];
    Py_ssize_t i = 0, t;
    for (t = 0; t < m; t++) pred[t] = 0.0f;
    for (; i + 4 <= k; i += 4) {
        const float *r0 = y + where[i] * n_y, *r1 = y + where[i + 1] * n_y;
        const float *r2 = y + where[i + 2] * n_y, *r3 = y + where[i + 3] * n_y;
        const float w0 = w[i], w1 = w[i + 1], w2 = w[i + 2], w3 = w[i + 3];
        for (t = 0; t < m; t++) pred[t] += w0 * r0[t] + w1 * r1[t] + w2 * r2[t] + w3 * r3[t];
    }
    for (; i + 2 <= k; i += 2) {
        const float *r0 = y + where[i] * n_y, *r1 = y + where[i + 1] * n_y;
        const float w0 = w[i], w1 = w[i + 1];
        for (t = 0; t < m; t++) pred[t] += w0 * r0[t] + w1 * r1[t];
    }
    for (; i < k; i++) {
        const float *r0 = y + where[i] * n_y;
        const float w0 = w[i];
        for (t = 0; t < m; t++) pred[t] += w0 * r0[t];
    }
    for (t = 0; t < m; t++) {
        const float v = pred[t];
        a[t] += v;
        aa[t] += v * v;
        ab[t] += v * truth[y0 + t];
    }
}

/* Returns 0, 1 if some query has no usable neighbour, or -1 if out of memory. */
INLINE int run_block(const Job *job, Py_ssize_t x0, Py_ssize_t x1, Py_ssize_t q0, Py_ssize_t q1) {
    const Py_ssize_t n_y = job->n_y, n_sizes = job->n_sizes, k_max = job->k_max;
    const size_t acc_len = 3 * (size_t)n_sizes * (size_t)n_y;
    float *acc = malloc(acc_len * sizeof(float));
    float *best = malloc((size_t)k_max * sizeof(float)), *w = malloc((size_t)k_max * sizeof(float));
    Py_ssize_t *where = malloc((size_t)k_max * sizeof(Py_ssize_t));
    float d[DIST_BLOCK];
    int status = 0;
    Py_ssize_t x, b0, q, s, i, y, j0;

    if (!acc || !best || !w || !where) { status = -1; goto done; }
    for (x = x0; x < x1; x++) {
        const Py_ssize_t dim = (Py_ssize_t)job->dims[x], k = (Py_ssize_t)job->nbrs[x];
        const float *lib = job->x_lib + x * job->e_max * job->n_lib;
        for (b0 = q0; b0 < q1; b0 += QUERY_BLOCK) {
            const Py_ssize_t b1 = b0 + QUERY_BLOCK < q1 ? b0 + QUERY_BLOCK : q1;
            memset(acc, 0, acc_len * sizeof(float));
            for (q = b0; q < b1; q++) {
                const float *query = job->x_query + (x * job->n_query + q) * job->e_max;
                const float *truth = job->y_query + q * n_y;
                Py_ssize_t from = 0;
                for (i = 0; i < k; i++) { best[i] = INFINITY; where[i] = 0; }
                for (s = 0; s < n_sizes; s++) {
                    const Py_ssize_t to = (Py_ssize_t)job->sizes[s];
                    float nearest, total = 0.0f;
                    Py_ssize_t used = 0;
                    for (j0 = from; j0 < to; j0 += DIST_BLOCK) {
                        const Py_ssize_t m = to - j0 < DIST_BLOCK ? to - j0 : DIST_BLOCK;
                        distances(lib + j0, job->n_lib, query, dim, m, d);
                        select_nearest(d, m, j0, job->lib_time, job->query_time[q],
                                       job->exclusion, k, best, where);
                    }
                    from = to;
                    if (!(best[0] < INFINITY)) { status = 1; goto done; }
                    nearest = sqrtf(best[0]);
                    /* Only keeps a zero distance from dividing by zero. */
                    if (nearest < FLT_MIN) nearest = FLT_MIN;
                    /* Ascending, so unfilled slots and underflowed weights are a tail. */
                    for (i = 0; i < k && best[i] < INFINITY; i++) {
                        w[i] = expf(-sqrtf(best[i]) / nearest);
                        if (!(w[i] > 0.0f)) break;
                        total += w[i];
                        used++;
                    }
                    for (i = 0; i < used; i++) w[i] /= total;
                    for (y = 0; y < n_y; y += TARGET_BLOCK)
                        accumulate(job, w, where, used, truth, y,
                                   n_y - y < TARGET_BLOCK ? n_y - y : TARGET_BLOCK, acc + 3 * s * n_y);
                }
            }
            for (s = 0; s < n_sizes; s++) {
                const size_t at = ((size_t)s * job->n_x + x) * n_y;
                const float *a = acc + 3 * s * n_y;
                for (y = 0; y < n_y; y++) job->sum_a[at + y] += a[y];
                for (y = 0; y < n_y; y++) job->sum_aa[at + y] += a[n_y + y];
                for (y = 0; y < n_y; y++) job->sum_ab[at + y] += a[2 * n_y + y];
            }
        }
    }
done:
    free(acc); free(best); free(w); free(where);
    return status;
}

/* One build has to serve every x86-64 CPU, so pick the instruction set at run time. */
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx512f,avx2,fma")))
static int run_avx512(const Job *j, Py_ssize_t a, Py_ssize_t b, Py_ssize_t c, Py_ssize_t d) { return run_block(j, a, b, c, d); }
__attribute__((target("avx2,fma")))
static int run_avx2(const Job *j, Py_ssize_t a, Py_ssize_t b, Py_ssize_t c, Py_ssize_t d) { return run_block(j, a, b, c, d); }
static int run_base(const Job *j, Py_ssize_t a, Py_ssize_t b, Py_ssize_t c, Py_ssize_t d) { return run_block(j, a, b, c, d); }
static int dispatch(const Job *j, Py_ssize_t a, Py_ssize_t b, Py_ssize_t c, Py_ssize_t d) {
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return __builtin_cpu_supports("avx512f") ? run_avx512(j, a, b, c, d) : run_avx2(j, a, b, c, d);
    return run_base(j, a, b, c, d);
}
#else
static int dispatch(const Job *j, Py_ssize_t a, Py_ssize_t b, Py_ssize_t c, Py_ssize_t d) { return run_block(j, a, b, c, d); }
#endif

static PyObject *py_run(PyObject *self, PyObject *args) {
    /* x_lib x_query y_lib y_query | dims nbrs sizes lib_time query_time | sum_a sum_aa sum_ab */
    Py_buffer v[12];
    Job job;
    Py_ssize_t x0, x1, q0, q1, i, want[12];
    int status = 0, ok = 1;
    (void)self;
    memset(&job, 0, sizeof job);
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*y*y*y*y*w*w*w*(nnnnnnn)(nnnn)",
                          &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9], &v[10], &v[11],
                          &job.n_x, &job.e_max, &job.n_lib, &job.n_query, &job.n_y, &job.n_sizes, &job.exclusion,
                          &x0, &x1, &q0, &q1))
        return NULL;
    want[0] = job.n_x * job.e_max * job.n_lib * 4;
    want[1] = job.n_x * job.n_query * job.e_max * 4;
    want[2] = job.n_lib * job.n_y * 4;
    want[3] = job.n_query * job.n_y * 4;
    want[4] = want[5] = job.n_x * 8;
    want[6] = job.n_sizes * 8;
    want[7] = job.n_lib * 8;
    want[8] = job.n_query * 8;
    want[9] = want[10] = want[11] = job.n_sizes * job.n_x * job.n_y * 8;
    for (i = 0; i < 12; i++) ok &= v[i].len == want[i];
    ok &= job.n_sizes > 0 && 0 <= x0 && x0 <= x1 && x1 <= job.n_x && 0 <= q0 && q0 <= q1 && q1 <= job.n_query;
    if (ok) {
        job.x_lib = v[0].buf; job.x_query = v[1].buf; job.y_lib = v[2].buf; job.y_query = v[3].buf;
        job.dims = v[4].buf; job.nbrs = v[5].buf; job.sizes = v[6].buf;
        job.lib_time = v[7].buf; job.query_time = v[8].buf;
        job.sum_a = v[9].buf; job.sum_aa = v[10].buf; job.sum_ab = v[11].buf;
        for (i = 0; i < job.n_x; i++) {
            ok &= job.dims[i] >= 1 && job.dims[i] <= job.e_max && job.nbrs[i] >= 1 && job.nbrs[i] <= job.n_lib;
            if (job.nbrs[i] > job.k_max) job.k_max = (Py_ssize_t)job.nbrs[i];
        }
        for (i = 0; i < job.n_sizes; i++)
            ok &= job.sizes[i] >= (i ? job.sizes[i - 1] : 1) && job.sizes[i] <= job.n_lib;
    }
    if (ok && x0 < x1) {
        Py_BEGIN_ALLOW_THREADS
        status = dispatch(&job, x0, x1, q0, q1);
        Py_END_ALLOW_THREADS
    }
    for (i = 0; i < 12; i++) PyBuffer_Release(&v[i]);
    if (!ok) { PyErr_SetString(PyExc_ValueError, "inconsistent kernel arguments"); return NULL; }
    if (status < 0) return PyErr_NoMemory();
    return PyBool_FromLong(status == 0);
}

static PyMethodDef methods[] = {
    {"run", py_run, METH_VARARGS, "Add one block's correlation sums; False if a query has no usable neighbour."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_fused", NULL, -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__fused(void) { return PyModule_Create(&module); }
