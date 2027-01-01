/*
 * S-Map cross mapping scored by a metric, a block of queries at a time.
 *
 * A query q fits y ~ b0 + b.x over the library with weights u, and predicts
 * b0 + b.q. That prediction is linear in the targets:
 *
 *     sum over l of h[l] y[l],   h[l] = u[l] (z0 + z.x[l]),   (X'UX) z = (1, q)
 *
 * so each query solves one small system, however many targets there are, and
 * all targets then share one matrix product with h. The normal matrices X'UX
 * are a matrix product as well, of u with the products of every two columns of
 * X, and `multiply` does both.
 *
 * No threading here. `run` handles a block of sources and queries without the
 * GIL, and utils/fused_smap.py hands disjoint blocks to a thread pool.
 */
#include "_kernel.h"

#if !defined(__GNUC__) && !defined(__clang__)
#error "needs GCC's vector extensions; without this kernel S-Map runs in PyTorch"
#endif
#pragma GCC diagnostic ignored "-Wpsabi" /* vectors are only passed between inlined functions */

#define WIDE 16            /* floats per vector; the compiler splits them to fit the CPU */
#define LIB_BLOCK 256      /* library points per matrix product block: fits L1, and keeps float32 sums short */
#define MAX_QUERIES 96     /* queries handled together; fewer over long libraries */
#if defined(__APPLE__)     /* for the matrix unit, see `multiply` */
#define TABLE_BYTES 4194304 /* what the weights of those queries may take (fits L2) */
#define MIN_QUERIES(pairs) ((pairs) * 2 / 5) /* enough to share the cost of making the column products */
#else
#define TABLE_BYTES 786432
#define MIN_QUERIES(pairs) 0
#endif
#define KEEP_BYTES 4194304 /* keep a source's column products up to this size */
#define RANK_TOL 1e-6      /* a column this close to the span of earlier ones adds nothing but rounding */

typedef float vec __attribute__((vector_size(4 * WIDE)));
typedef int32_t ivec __attribute__((vector_size(4 * WIDE)));
/* The same at any address. Copying with memcpy instead makes GCC go through the stack in small pieces. */
typedef float loose __attribute__((vector_size(4 * WIDE), aligned(4), may_alias));
typedef int32_t iloose __attribute__((vector_size(4 * WIDE), aligned(4), may_alias));

typedef struct {
    Py_ssize_t n_x, e_max, n_lib, n_query, n_y, exclusion;
    double theta, ridge;     /* theta < 0: weights exp(-distance) without a scale */
    const float *x_lib;      /* [n_x][e_max][n_lib] */
    const float *x_query;    /* [n_x][n_query][e_max] */
    const float *y_lib;      /* [panels][n_lib][WIDE], or [n_lib][panels][WIDE] if BY_ROW */
    const float *y_query;    /* [n_query][n_y], less the column means in y_mean */
    const float *y_mean;     /* [n_y] */
    const long long *dims;
    const int32_t *lib_time, *query_time;
    int keep;
    double *sums;            /* [sums_kept][n_x][n_y] */
    float *preds;            /* [n_x][n_query][n_y], less y_mean, instead of sums if keep is PREDICTIONS */
} Job;

INLINE vec load(const float *p) { return *(const loose *)p; }
INLINE void store(float *p, vec v) { *(loose *)p = v; }
INLINE vec all(float f) { return f - (vec){0}; }

/* exp(x) for x <= 0 to about one unit in the last place; 0 below -87, and NaN stays NaN. */
INLINE vec exp_neg(vec x) {
    const vec low = all(-87.0f), shift = all(12582912.0f); /* 1.5 * 2^23 leaves the rounded value in the low bits */
    const ivec under = x < low;
    const vec n = x * 1.44269504f + shift, k = n - shift;
    const vec r = (x - k * 0.693359375f) + k * 2.12194440e-4f;
    vec p = all(1.9875691500e-4f);
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = (p * r) * r + r + 1.0f;
    p *= (vec)(((ivec)n << 23) + 0x3f800000);
    return (vec)((ivec)p & ~under);
}

#if defined(__APPLE__)
/* Apple's own product runs on the matrix unit, several times faster than any loop over vectors. Declared here
   because the header marks this entry point, the only one on older systems, as deprecated. */
#define BY_ROW 1 /* all targets of a library point lie together, not in groups of WIDE */
extern void cblas_sgemm(int order, int trans_a, int trans_b, int m, int n, int k, float alpha, const float *a, int lda,
                        const float *b, int ldb, float beta, float *c, int ldc);
#else
#define BY_ROW 0
#endif

/*
 * out[q] += sum over l of h[q][l] y[l], for Q rows and P panels (1 or 2) whose
 * sums stay in registers. They are separate variables because GCC sometimes
 * keeps an array of them in memory, which makes this four times slower.
 */
#define EACH_1(F) F(0)
#define EACH_3(F) F(0) F(1) F(2)
#define EACH_6(F) EACH_3(F) F(3) F(4) F(5)
#define EACH_12(F) EACH_6(F) F(6) F(7) F(8) F(9) F(10) F(11)
#define ZERO(q) vec a##q = all(0.0f), b##q = a##q;
#define ADD(q) { const float w = h[q * h_row + l]; a##q += w * v0; if (P == 2) b##q += w * v1; }
#define KEEP(q) { float *to = out + q * out_row; store(to, load(to) + a##q); \
                  if (P == 2) store(to + WIDE, load(to + WIDE) + b##q); }
#define DEFINE_ROWS(Q) \
INLINE void rows_##Q(const float *h, Py_ssize_t h_row, const float *y, Py_ssize_t y_row, Py_ssize_t panel, \
                     Py_ssize_t n, float *out, Py_ssize_t out_row, const int P) { \
    Py_ssize_t l; \
    EACH_##Q(ZERO) \
    for (l = 0; l < n; l++) { \
        const vec v0 = load(y + l * y_row), v1 = P == 2 ? load(y + l * y_row + panel) : v0; \
        EACH_##Q(ADD) \
    } \
    EACH_##Q(KEEP) \
}
DEFINE_ROWS(1)
DEFINE_ROWS(3)
DEFINE_ROWS(6)
DEFINE_ROWS(12)

INLINE void some_panels(const float *h, Py_ssize_t h_row, Py_ssize_t n_q, const float *y, Py_ssize_t y_row,
                        Py_ssize_t panel, Py_ssize_t n, float *out, Py_ssize_t out_row, const int Q0, const int P) {
    Py_ssize_t q = 0;
#define ROWS(Q) for (; q + Q <= n_q; q += Q) rows_##Q(h + q * h_row, h_row, y, y_row, panel, n, out + q * out_row, out_row, P);
    if (Q0 == 12) ROWS(12)
    if (Q0 == 6) ROWS(6)
    ROWS(3)
    ROWS(1)
}

/* The same for any number of rows and panels. Q0 x P0 is what fills the CPU's registers. */
INLINE void multiply(const float *h, Py_ssize_t h_row, Py_ssize_t n_q, const float *y, Py_ssize_t y_row,
                     Py_ssize_t panel, Py_ssize_t panels, Py_ssize_t n, float *out, Py_ssize_t out_row,
                     const int Q0, const int P0) {
    Py_ssize_t p = 0;
#if BY_ROW
    if (panels > 1) {
        cblas_sgemm(101, 111, 111, (int)n_q, (int)(panels * WIDE), (int)n, 1.0f, h, (int)h_row, y, (int)y_row,
                    1.0f, out, (int)out_row);
        return;
    }
#endif
    if (P0 == 2)
        for (; p + 2 <= panels; p += 2)
            some_panels(h, h_row, n_q, y + p * panel, y_row, panel, n, out + p * WIDE, out_row, Q0, 2);
    for (; p < panels; p++)
        some_panels(h, h_row, n_q, y + p * panel, y_row, panel, n, out + p * WIDE, out_row, Q0, 1);
}

/* Distances from one query to library points [0, n), their sum over all of them. */
INLINE double distances(const float *restrict lib, Py_ssize_t stride, const float *restrict q,
                        Py_ssize_t dim, Py_ssize_t n, float *restrict d) {
    double total = 0.0;
    Py_ssize_t from, e, j;
    for (from = 0; from < n; from += 1024) {
        const Py_ssize_t m = n - from < 1024 ? n - from : 1024;
        float *restrict to = d + from;
        float part[WIDE] = {0};
        for (j = 0; j < m; j++) to[j] = 0.0f;
        for (e = 0; e + 4 <= dim; e += 4) {
            const float *restrict l0 = lib + e * stride + from, *restrict l1 = l0 + stride;
            const float *restrict l2 = l1 + stride, *restrict l3 = l2 + stride;
            const float q0 = q[e], q1 = q[e + 1], q2 = q[e + 2], q3 = q[e + 3];
            for (j = 0; j < m; j++) {
                const float a = l0[j] - q0, b = l1[j] - q1, c = l2[j] - q2, g = l3[j] - q3;
                to[j] += a * a + b * b + c * c + g * g;
            }
        }
        for (; e < dim; e++) {
            const float *restrict l0 = lib + e * stride + from;
            const float q0 = q[e];
            for (j = 0; j < m; j++) { const float a = l0[j] - q0; to[j] += a * a; }
        }
        for (j = 0; j < m; j++) to[j] = sqrtf(to[j]);
        for (j = 0; j + WIDE <= m; j += WIDE) for (e = 0; e < WIDE; e++) part[e] += to[j + e];
        for (; j < m; j++) total += to[j];
        for (e = 0; e < WIDE; e++) total += part[e];
    }
    return total;
}

/*
 * Distances to squared weights, zero inside the exclusion window. Buffers reach
 * to a multiple of WIDE. The fit does not depend on the scale of its weights, so
 * without a ridge the nearest usable point gets weight one and a large theta
 * cannot underflow all of them. Returns 1 if no point is usable.
 */
INLINE int weights(float *restrict d, const int32_t *restrict time, int32_t now, int32_t exclusion,
                   Py_ssize_t n, float rate, int rescale) {
    const vec unused = all(-1.0f);
    vec low = all(INFINITY);
    ivec any = {0};
    Py_ssize_t j;
    int e, some = 0;
    float nearest = INFINITY;
    for (j = 0; j < n; j += WIDE) {
        const ivec t = *(const iloose *)(time + j) - now;
        ivec skip, nearer;
        vec v = load(d + j);
        skip = (t <= exclusion) & (-t <= exclusion);
        v = (vec)(((ivec)v & ~skip) | ((ivec)unused & skip));
        store(d + j, v);
        nearer = (v >= 0.0f) & (v < low);
        low = (vec)(((ivec)v & nearer) | ((ivec)low & ~nearer));
        any |= v != unused;
    }
    for (e = 0; e < WIDE; e++) { nearest = low[e] < nearest ? low[e] : nearest; some |= any[e]; }
    if (!some) return 1;
    if (!rescale || !(nearest < INFINITY)) nearest = 0.0f;
    for (j = 0; j < n; j += WIDE) {
        const vec v = load(d + j);
        store(d + j, (vec)((ivec)exp_neg((v - nearest) * rate) & ~(v < 0.0f)));
    }
    return 0;
}

/* The products of every two entries of each design row (1, x), as rows of `width` floats. */
INLINE void column_products(const float *lib, Py_ssize_t stride, Py_ssize_t f, Py_ssize_t n,
                            float *restrict row, float *restrict out, Py_ssize_t width) {
    Py_ssize_t l, i, j;
    for (l = 0; l < n; l++) {
        float *to = out + l * width;
        row[0] = 1.0f;
        for (i = 1; i < f; i++) row[i] = lib[(i - 1) * stride + l];
        for (i = 0; i < f; i++) {          /* row i of the upper triangle; stores run over into row i + 1 */
            const vec a = all(row[i]);
            for (j = i; j < f; j += WIDE) store(to + (j - i), a * load(row + j));
            to += f - i;
        }
    }
}

/*
 * Solve A z = b for the symmetric A whose upper triangle is `tri`, by Cholesky
 * on A scaled to a unit diagonal. A column that earlier ones already span, such
 * as one that never changes, is left out: predictions do not need it.
 */
INLINE void solve(const double *tri, Py_ssize_t f, const float *query, double *a, double *scale, double *z) {
    Py_ssize_t i, j, k;
    for (i = 0, k = 0; i < f; k += f - i, i++) scale[i] = tri[k] > 0 || tri[k] != tri[k] ? 1.0 / sqrt(tri[k]) : 0.0;
    for (i = 0, k = 0; i < f; i++) for (j = i; j < f; j++, k++) a[j * f + i] = tri[k] * scale[i] * scale[j];
    for (i = 0; i < f; i++) {
        double d = a[i * f + i], s = (i ? query[i - 1] : 1.0) * scale[i];
        for (k = 0; k < i; k++) { d -= a[i * f + k] * a[i * f + k]; s -= a[i * f + k] * z[k]; }
        d = d <= RANK_TOL ? 0.0 : 1.0 / sqrt(d);
        a[i * f + i] = d;
        z[i] = s * d;
        for (j = i + 1; j < f; j++) {
            double v = a[j * f + i];
            for (k = 0; k < i; k++) v -= a[j * f + k] * a[i * f + k];
            a[j * f + i] = v * d;
        }
    }
    for (i = f - 1; i >= 0; i--) {
        double s = z[i];
        for (k = i + 1; k < f; k++) s -= a[k * f + i] * z[k];
        z[i] = s * a[i * f + i];
    }
    for (i = 0; i < f; i++) z[i] *= scale[i];
}

static void *aligned(size_t bytes, void **raw) {
    *raw = malloc(bytes + 64);
    return *raw ? (void *)(((uintptr_t)*raw + 63) & ~(uintptr_t)63) : NULL;
}

/* Returns 0, 1 if some query has no usable library point, or -1 if out of memory. */
INLINE int run_block(const Job *job, Py_ssize_t x0, Py_ssize_t x1, Py_ssize_t q0, Py_ssize_t q1,
                     const int Q0, const int P0) {
    const Py_ssize_t n_y = job->n_y, n_lib = job->n_lib, f_max = job->e_max + 1;
    const Py_ssize_t row = (n_lib + WIDE - 1) / WIDE * WIDE, y_panels = (n_y + WIDE - 1) / WIDE;
    const Py_ssize_t wide_max = (f_max * (f_max + 1) / 2 + 2 * WIDE - 1) / WIDE * WIDE;
    const int keep = n_lib * wide_max * 4 <= KEEP_BYTES;
    Py_ssize_t step = TABLE_BYTES / (4 * row), x, b0, q, l0, l, i, y;
    void *raw[5] = {0};
    float *table, *products, *pred, *normal;
    double *work;
    int status = 0;

    if (step < MIN_QUERIES(wide_max)) step = MIN_QUERIES(wide_max);
    step = step < 2 * Q0 ? 2 * Q0 : (step > MAX_QUERIES ? MAX_QUERIES : step) / Q0 * Q0;
    table = aligned((size_t)(step * row) * 4, &raw[0]);
    products = aligned((size_t)((keep ? n_lib : LIB_BLOCK) * wide_max + f_max + 2 * WIDE) * 4, &raw[1]);
    pred = aligned((size_t)(step * y_panels * WIDE) * 4, &raw[2]);
    normal = aligned((size_t)(step * wide_max) * 4, &raw[3]);
    work = aligned((size_t)(step * wide_max + f_max * f_max + 2 * f_max + 3 * n_y) * 8, &raw[4]);
    if (!table || !products || !pred || !normal || !work) { status = -1; goto done; }

    for (x = x0; x < x1; x++) {
        const Py_ssize_t dim = (Py_ssize_t)job->dims[x], f = dim + 1, pairs = f * (f + 1) / 2;
        const Py_ssize_t panels = (pairs + WIDE - 1) / WIDE, wide = (panels + 1) * WIDE;
        const float *lib = job->x_lib + x * job->e_max * n_lib;
        float *design = products + (keep ? n_lib : LIB_BLOCK) * wide_max;
        double *tri = work, *a = tri + step * wide_max, *scale = a + f_max * f_max, *z = scale + f_max;
        memset(design, 0, (size_t)(f_max + 2 * WIDE) * 4);
        if (keep) column_products(lib, n_lib, f, n_lib, design, products, wide);
        for (b0 = q0; b0 < q1; b0 += step) {
            const Py_ssize_t m = q1 - b0 < step ? q1 - b0 : step;
            const float *query = job->x_query + (x * job->n_query + b0) * job->e_max;
            for (q = 0; q < m; q++) {
                float *u = table + q * row;
                const double mean = distances(lib, n_lib, query + q * job->e_max, dim, n_lib, u) / (double)n_lib;
                const double rate = job->theta < 0 ? -2.0 : -2.0 * job->theta / (mean < 1e-12 ? 1e-12 : mean);
                for (l = n_lib; l < row; l++) u[l] = -1.0f;
                if (weights(u, job->lib_time, job->query_time[b0 + q], (int32_t)job->exclusion, row,
                            (float)rate, !(job->ridge > 0))) { status = 1; goto done; }
            }
            /* Normal matrices, in float32 within a block of the library and float64 across blocks. */
            memset(tri, 0, (size_t)(m * wide) * 8);
            for (l0 = 0; l0 < n_lib; l0 += LIB_BLOCK) {
                const Py_ssize_t n = n_lib - l0 < LIB_BLOCK ? n_lib - l0 : LIB_BLOCK;
                if (!keep) column_products(lib + l0, n_lib, f, n, design, products, wide);
                memset(normal, 0, (size_t)(m * wide) * 4);
                multiply(table + l0, row, m, products + (keep ? l0 * wide : 0), wide, WIDE, panels, n,
                         normal, wide, Q0, P0);
                for (i = 0; i < m * wide; i++) tri[i] += normal[i];
            }
            /* One solve per query turns its weights into what each library point adds to a prediction. */
            for (q = 0; q < m; q++) {
                float *restrict u = table + q * row;
                double *t = tri + q * wide;
                if (job->ridge > 0) for (i = 0, l = 0; i < f; l += f - i, i++) t[l] += job->ridge;
                solve(t, f, query + q * job->e_max, a, scale, z);
                for (l0 = 0; l0 < n_lib; l0 += 1024) {
                    const Py_ssize_t n = n_lib - l0 < 1024 ? n_lib - l0 : 1024;
                    float h[1024];
                    for (l = 0; l < n; l++) h[l] = (float)z[0];
                    for (i = 0; i + 4 <= dim; i += 4) {
                        const float *restrict c0 = lib + i * n_lib + l0, *restrict c1 = c0 + n_lib;
                        const float *restrict c2 = c1 + n_lib, *restrict c3 = c2 + n_lib;
                        const float z0 = (float)z[i + 1], z1 = (float)z[i + 2], z2 = (float)z[i + 3], z3 = (float)z[i + 4];
                        for (l = 0; l < n; l++) h[l] += z0 * c0[l] + z1 * c1[l] + z2 * c2[l] + z3 * c3[l];
                    }
                    for (; i < dim; i++) {
                        const float *restrict c0 = lib + i * n_lib + l0;
                        const float z0 = (float)z[i + 1];
                        for (l = 0; l < n; l++) h[l] += z0 * c0[l];
                    }
                    for (l = 0; l < n; l++) u[l0 + l] *= h[l];
                }
            }
            memset(pred, 0, (size_t)(m * y_panels * WIDE) * 4);
#if BY_ROW
            multiply(table, row, m, job->y_lib, y_panels * WIDE, WIDE, y_panels, n_lib, pred, y_panels * WIDE, Q0, P0);
#else
            for (l0 = 0; l0 < n_lib; l0 += LIB_BLOCK)
                multiply(table + l0, row, m, job->y_lib + l0 * WIDE, WIDE, n_lib * WIDE, y_panels,
                         n_lib - l0 < LIB_BLOCK ? n_lib - l0 : LIB_BLOCK, pred, y_panels * WIDE, Q0, P0);
#endif
            for (y = 0; y < n_y; y += 256) {
                const Py_ssize_t n = n_y - y < 256 ? n_y - y : 256;
                float s[MAX_SUMS * 256] = {0};
                for (q = 0; q < m; q++) {
                    float *restrict p = pred + q * y_panels * WIDE + y;
                    for (i = 0; i < n; i++) p[i] -= job->y_mean[y + i];
                    if (job->keep == PREDICTIONS)
                        memcpy(job->preds + (x * job->n_query + b0 + q) * n_y + y, p, (size_t)n * 4);
                    else
                        add_scores(job->keep, p, job->y_query + (b0 + q) * n_y + y, n, s, 256);
                }
                if (job->keep == PREDICTIONS) continue;
                for (l = 0; l < sums_kept(job->keep); l++) {
                    double *to = job->sums + (l * job->n_x + x) * n_y + y;
                    for (i = 0; i < n; i++) to[i] += s[l * 256 + i];
                }
            }
        }
    }
done:
    for (i = 0; i < 5; i++) free(raw[i]);
    return status;
}

/* One build has to serve every x86-64 CPU, so pick the instruction set at run time. */
#define ARGS const Job *j, Py_ssize_t a, Py_ssize_t b, Py_ssize_t c, Py_ssize_t d
#if defined(__x86_64__)
__attribute__((target("avx512f,avx2,fma"))) static int run_avx512(ARGS) { return run_block(j, a, b, c, d, 12, 2); }
__attribute__((target("avx2,fma"))) static int run_avx2(ARGS) { return run_block(j, a, b, c, d, 6, 1); }
static int run_base(ARGS) { return run_block(j, a, b, c, d, 3, 1); }
static int dispatch(ARGS) {
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return __builtin_cpu_supports("avx512f") ? run_avx512(j, a, b, c, d) : run_avx2(j, a, b, c, d);
    return run_base(j, a, b, c, d);
}
#else
static int dispatch(ARGS) { return run_block(j, a, b, c, d, 6, 1); }
#endif

static PyObject *py_run(PyObject *self, PyObject *args) {
    /* x_lib x_query y_lib y_query y_mean | dims lib_time query_time | sums or predictions */
    Py_buffer v[9];
    Job job;
    Py_ssize_t x0, x1, q0, q1, i, want[9];
    int status = 0, ok = 1;
    (void)self;
    memset(&job, 0, sizeof job);
    if (!PyArg_ParseTuple(args, "y*y*y*y*y*y*y*y*w*(nnnnnn)(dd)(nnnn)i",
                          &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8],
                          &job.n_x, &job.e_max, &job.n_lib, &job.n_query, &job.n_y, &job.exclusion,
                          &job.theta, &job.ridge, &x0, &x1, &q0, &q1, &job.keep))
        return NULL;
    want[0] = job.n_x * job.e_max * job.n_lib * 4;
    want[1] = job.n_x * job.n_query * job.e_max * 4;
    want[2] = (job.n_y + WIDE - 1) / WIDE * WIDE * job.n_lib * 4;
    want[3] = job.keep == PREDICTIONS ? 0 : job.n_query * job.n_y * 4; /* then not read */
    want[4] = job.n_y * 4;
    want[5] = job.n_x * 8;
    want[6] = (job.n_lib + WIDE - 1) / WIDE * WIDE * 4; /* whole vectors are read */
    want[7] = job.n_query * 4;
    want[8] = job.n_x * job.n_y * (job.keep == PREDICTIONS ? job.n_query * 4 : sums_kept(job.keep) * 8);
    for (i = 0; i < 9; i++) ok &= v[i].len == want[i];
    ok &= CORRELATION <= job.keep && job.keep <= PREDICTIONS;
    ok &= job.n_lib > 0 && -1 <= job.exclusion && job.exclusion <= INT32_MAX;
    ok &= 0 <= x0 && x0 <= x1 && x1 <= job.n_x && 0 <= q0 && q0 <= q1 && q1 <= job.n_query;
    if (ok) {
        job.x_lib = v[0].buf; job.x_query = v[1].buf; job.y_lib = v[2].buf; job.y_query = v[3].buf;
        job.y_mean = v[4].buf; job.dims = v[5].buf; job.lib_time = v[6].buf; job.query_time = v[7].buf;
        job.sums = v[8].buf; job.preds = v[8].buf;
        for (i = 0; i < job.n_x; i++) ok &= job.dims[i] >= 1 && job.dims[i] <= job.e_max;
    }
    if (ok && x0 < x1) {
        Py_BEGIN_ALLOW_THREADS
        status = dispatch(&job, x0, x1, q0, q1);
        Py_END_ALLOW_THREADS
    }
    for (i = 0; i < 9; i++) PyBuffer_Release(&v[i]);
    if (!ok) { PyErr_SetString(PyExc_ValueError, "inconsistent kernel arguments"); return NULL; }
    if (status < 0) return PyErr_NoMemory();
    return PyBool_FromLong(status == 0);
}

static PyMethodDef methods[] = {
    {"run", py_run, METH_VARARGS, "Add one block's sums, or store its predictions; False if a query has no usable library point."},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_smap", NULL, -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__smap(void) {
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddIntConstant(m, "BY_ROW", BY_ROW)) { Py_DECREF(m); return NULL; }
    return m;
}
