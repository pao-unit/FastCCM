/*
 * Simplex cross mapping scored by a metric, one query at a time.
 *
 * For each source and query: the k nearest library columns, see _neighbors.h,
 * exponential weights, the weighted average of every target, and the running
 * sums the metric needs. Nothing of size queries x library or queries x
 * targets is ever stored, so the work stays in cache. Only a metric that needs
 * all predictions at once gets them, see `keep`.
 *
 * Several library sizes are scored in one scan when they are nested prefixes of
 * one library: the running k nearest are read off as the scan passes each size.
 *
 * No threading here. `run` handles a block of sources and queries without the
 * GIL, and utils/fused_simplex.py hands disjoint blocks to a thread pool.
 */
#include "_neighbors.h"

#define QUERY_BLOCK 256 /* queries summed in float32 before moving to float64 */
#define DIST_BLOCK 1024 /* library columns per distance block (fits L1) */
#define TARGET_BLOCK 512

typedef struct {
    Py_ssize_t n_x, e_max, n_lib, n_query, n_y, n_sizes, k_max, exclusion;
    const float *x_lib;    /* [n_x][e_max][n_lib] */
    const float *x_query;  /* [n_x][n_query][e_max] */
    const float *y_lib;    /* [n_lib][n_y] */
    const float *y_query;  /* [n_query][n_y] */
    const long long *dims, *nbrs, *sizes, *lib_time, *query_time;
    int keep, search;
    Forest **forests;      /* [n_x], or NULL to grow them here, each while its source is in use */
    double *sums;          /* [sums_kept][n_sizes][n_x][n_y] */
    float *preds;          /* [n_sizes][n_x][n_query][n_y], instead of sums if keep is PREDICTIONS */
} Job;

/* Predict one block of targets. */
INLINE void predict(const Job *job, const float *w, const Py_ssize_t *where, Py_ssize_t k,
                    Py_ssize_t y0, Py_ssize_t m, float *RESTRICT pred) {
    const float *y = job->y_lib + y0;
    const Py_ssize_t n_y = job->n_y;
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
}

/* Returns 0, 1 if some query has no usable neighbour, or -1 if out of memory. */
INLINE int run_block(const Job *job, Py_ssize_t x0, Py_ssize_t x1, Py_ssize_t q0, Py_ssize_t q1) {
    const Py_ssize_t n_y = job->n_y, n_sizes = job->n_sizes, k_max = job->k_max;
    const Py_ssize_t n_sums = sums_kept(job->keep);
    const size_t acc_len = (size_t)(n_sums * n_sizes * n_y);
    float *acc = malloc(acc_len * sizeof(float));
    float *best = malloc((size_t)k_max * sizeof(float)), *w = malloc((size_t)k_max * sizeof(float));
    Py_ssize_t *where = malloc((size_t)k_max * sizeof(Py_ssize_t));
    Py_ssize_t *opened = malloc((size_t)n_sizes * sizeof(Py_ssize_t)); /* boxes so far, -1: now scanning */
    float *near = malloc((size_t)(job->n_lib / (LEAF * GROUP) + 32) * sizeof(float));
    Forest *grown = NULL;
    float d[DIST_BLOCK], pred[TARGET_BLOCK];
    int status = 0;
    Py_ssize_t x, b0, q, s, i, y, j0;

    if (!acc || !best || !w || !where || !opened || !near) { status = -1; goto done; }
    for (x = x0; x < x1; x++) {
        const Py_ssize_t dim = (Py_ssize_t)job->dims[x], k = (Py_ssize_t)job->nbrs[x];
        const float *lib = job->x_lib + x * job->e_max * job->n_lib;
        const Forest *forest = job->forests ? job->forests[x] : NULL;
        if (!forest && job->search != SEARCH_SCAN) {
            fell(grown);
            forest = grown = plant(lib, job->n_lib, dim, job->sizes, n_sizes, job->lib_time, job->search);
            if (!grown) { status = -1; goto done; }
        }
        for (s = 0; s < n_sizes; s++) opened[s] = forest && forest->trees[s] ? 0 : -1;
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
                    if (opened[s] >= 0) {
                        const Tree *tree = forest->trees[s];
                        const Py_ssize_t done = q - q0 + 1;
                        opened[s] += search_tree(tree, query, dim, job->query_time[q], job->exclusion, k,
                                                 near, best, where);
                        if (job->search == SEARCH_AUTO && done % 16 == 0
                                && (double)opened[s] > OPEN_LIMIT(dim) * (double)done * (double)tree->leaves) opened[s] = -1;
                    } else for (j0 = from; j0 < to; j0 += DIST_BLOCK) {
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
                    for (y = 0; y < n_y; y += TARGET_BLOCK) {
                        const Py_ssize_t m = n_y - y < TARGET_BLOCK ? n_y - y : TARGET_BLOCK;
                        predict(job, w, where, used, y, m, pred);
                        if (job->keep == PREDICTIONS)
                            memcpy(job->preds + ((s * job->n_x + x) * job->n_query + q) * n_y + y, pred, (size_t)m * 4);
                        else
                            add_scores(job->keep, pred, truth + y, m, acc + n_sums * s * n_y + y, n_y);
                    }
                }
            }
            if (job->keep == PREDICTIONS) continue;
            for (s = 0; s < n_sizes; s++)
                for (i = 0; i < n_sums; i++) {
                    double *to = job->sums + ((i * n_sizes + s) * job->n_x + x) * n_y;
                    const float *from = acc + (n_sums * s + i) * n_y;
                    for (y = 0; y < n_y; y++) to[y] += from[y];
                }
        }
    }
done:
    fell(grown);
    free(acc); free(best); free(w); free(where); free(opened); free(near);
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

static void drop(PyObject *capsule) { fell(PyCapsule_GetPointer(capsule, "forest")); }

static PyObject *py_plant(PyObject *self, PyObject *args) {
    /* x_lib | dims sizes lib_time */
    Py_buffer v[4];
    Py_ssize_t n_x, e_max, n_lib, n_sizes, x, i;
    Forest *forest = NULL;
    PyObject *capsule;
    int search, ok;
    (void)self;
    if (!PyArg_ParseTuple(args, "y*y*y*y*(nnnn)ni", &v[0], &v[1], &v[2], &v[3], &n_x, &e_max, &n_lib, &n_sizes, &x, &search))
        return NULL;
    ok = v[0].len == n_x * e_max * n_lib * 4 && v[1].len == n_x * 8 && v[2].len == n_sizes * 8 && v[3].len == n_lib * 8;
    ok &= 0 <= x && x < n_x && n_lib <= INT32_MAX;
    if (ok) {
        const long long dim = ((const long long *)v[1].buf)[x], *sizes = v[2].buf;
        ok &= dim >= 1 && dim <= e_max;
        for (i = 0; i < n_sizes; i++) ok &= sizes[i] >= (i ? sizes[i - 1] : 1) && sizes[i] <= n_lib;
        if (ok) {
            Py_BEGIN_ALLOW_THREADS
            forest = plant((const float *)v[0].buf + x * e_max * n_lib, n_lib, (Py_ssize_t)dim, sizes, n_sizes, v[3].buf, search);
            Py_END_ALLOW_THREADS
        }
    }
    for (i = 0; i < 4; i++) PyBuffer_Release(&v[i]);
    if (!ok) { PyErr_SetString(PyExc_ValueError, "inconsistent kernel arguments"); return NULL; }
    if (!forest) return PyErr_NoMemory();
    capsule = PyCapsule_New(forest, "forest", drop);
    if (!capsule) fell(forest);
    return capsule;
}

/* The trees of every source from a list of capsules, or NULL with an exception. */
static Forest **unpack(PyObject *list, const Job *job) {
    Forest **forests;
    Py_ssize_t i;
    if (!PyList_Check(list) || PyList_GET_SIZE(list) != job->n_x) {
        PyErr_SetString(PyExc_ValueError, "needs the trees of every source");
        return NULL;
    }
    forests = malloc((size_t)(job->n_x + 1) * sizeof *forests);
    if (!forests) { PyErr_NoMemory(); return NULL; }
    for (i = 0; i < job->n_x; i++) {
        forests[i] = PyCapsule_GetPointer(PyList_GET_ITEM(list, i), "forest");
        if (forests[i] && (forests[i]->dim != job->dims[i] || forests[i]->n_lib != job->n_lib || forests[i]->n_sizes != job->n_sizes))
            PyErr_SetString(PyExc_ValueError, "trees of another library");
        if (PyErr_Occurred()) { free(forests); return NULL; }
    }
    return forests;
}

static PyObject *py_run(PyObject *self, PyObject *args) {
    /* x_lib x_query y_lib y_query | dims nbrs sizes lib_time query_time | sums or predictions */
    Py_buffer v[10];
    Job job;
    PyObject *trees;
    Py_ssize_t x0, x1, q0, q1, i, want[10];
    int status = 0, ok = 1;
    (void)self;
    memset(&job, 0, sizeof job);
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*y*y*y*y*w*(nnnnnnn)(nnnn)iiO",
                          &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9],
                          &job.n_x, &job.e_max, &job.n_lib, &job.n_query, &job.n_y, &job.n_sizes, &job.exclusion,
                          &x0, &x1, &q0, &q1, &job.keep, &job.search, &trees))
        return NULL;
    want[0] = job.n_x * job.e_max * job.n_lib * 4;
    want[1] = job.n_x * job.n_query * job.e_max * 4;
    want[2] = job.n_lib * job.n_y * 4;
    want[3] = job.keep == PREDICTIONS ? 0 : job.n_query * job.n_y * 4; /* then not read */
    want[4] = want[5] = job.n_x * 8;
    want[6] = job.n_sizes * 8;
    want[7] = job.n_lib * 8;
    want[8] = job.n_query * 8;
    want[9] = job.n_sizes * job.n_x * job.n_y * (job.keep == PREDICTIONS ? job.n_query * 4 : sums_kept(job.keep) * 8);
    for (i = 0; i < 10; i++) ok &= v[i].len == want[i];
    ok &= CORRELATION <= job.keep && job.keep <= PREDICTIONS;
    ok &= SEARCH_SCAN <= job.search && job.search <= SEARCH_TREE;
    if (job.n_lib > INT32_MAX) job.search = SEARCH_SCAN; /* trees store 32-bit columns */
    ok &= job.n_sizes > 0 && 0 <= x0 && x0 <= x1 && x1 <= job.n_x && 0 <= q0 && q0 <= q1 && q1 <= job.n_query;
    if (ok) {
        job.x_lib = v[0].buf; job.x_query = v[1].buf; job.y_lib = v[2].buf; job.y_query = v[3].buf;
        job.dims = v[4].buf; job.nbrs = v[5].buf; job.sizes = v[6].buf;
        job.lib_time = v[7].buf; job.query_time = v[8].buf;
        job.sums = v[9].buf; job.preds = v[9].buf;
        for (i = 0; i < job.n_x; i++) {
            ok &= job.dims[i] >= 1 && job.dims[i] <= job.e_max && job.nbrs[i] >= 1 && job.nbrs[i] <= job.n_lib;
            if (job.nbrs[i] > job.k_max) job.k_max = (Py_ssize_t)job.nbrs[i];
        }
        for (i = 0; i < job.n_sizes; i++)
            ok &= job.sizes[i] >= (i ? job.sizes[i - 1] : 1) && job.sizes[i] <= job.n_lib;
    }
    if (ok && job.search != SEARCH_SCAN && trees != Py_None) {
        job.forests = unpack(trees, &job);
        if (!job.forests) { for (i = 0; i < 10; i++) PyBuffer_Release(&v[i]); return NULL; }
    }
    if (ok && x0 < x1) {
        Py_BEGIN_ALLOW_THREADS
        status = dispatch(&job, x0, x1, q0, q1);
        Py_END_ALLOW_THREADS
    }
    free(job.forests);
    for (i = 0; i < 10; i++) PyBuffer_Release(&v[i]);
    if (!ok) { PyErr_SetString(PyExc_ValueError, "inconsistent kernel arguments"); return NULL; }
    if (status < 0) return PyErr_NoMemory();
    return PyBool_FromLong(status == 0);
}

static PyMethodDef methods[] = {
    {"plant", py_plant, METH_VARARGS, "The k-d trees of one source, for runs that share them."},
    {"run", py_run, METH_VARARGS, "Add one block's sums, or store its predictions; False if a query has no usable neighbour."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_fused", NULL, -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__fused(void) { return PyModule_Create(&module); }
