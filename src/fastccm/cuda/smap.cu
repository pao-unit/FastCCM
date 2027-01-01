// S-Map cross mapping scored by correlation. A query q fits y ~ b0 + b.x over the library with weights u and predicts
//     b0 + b.q = sum over l of h[l] y[l],   h[l] = u[l] (z0 + z.x[l]),   (X'UX) z = (1, q),
// one small system per query however many targets there are. The kernels make u, z and h; smap.py multiplies matrices
// for X'UX and for the predictions.
//   weigh   : the threads of a block share out the library and write the weights of QT queries.
//   solve   : a thread solves the system of one query.
//   project : turns u into h in place.
//   score   : running sums for the correlations.
//
// Compiled by NVRTC without any headers, for one value each of
//   E  : embedding width
//   QT : queries per block, so that each library value a thread loads serves QT of them
#define INF __int_as_float(0x7f800000)
#define RANK_TOL 1e-6      // a column this close to the span of earlier ones adds nothing but rounding

__device__ __forceinline__ void distances(const float4* p, const float (&at)[QT][E], float (&d)[QT][4]) {
#pragma unroll
    for (int e = 0; e < E; e++) {
        const float4 l = p[e];
#pragma unroll
        for (int s = 0; s < QT; s++) {
            const float a = l.x - at[s][e], b = l.y - at[s][e], c = l.z - at[s][e], f = l.w - at[s][e];
            d[s][0] = e ? d[s][0] + a * a : a * a; d[s][1] = e ? d[s][1] + b * b : b * b;
            d[s][2] = e ? d[s][2] + c * c : c * c; d[s][3] = e ? d[s][3] + f * f : f * f;
        }
    }
#pragma unroll
    for (int s = 0; s < QT; s++)
#pragma unroll
        for (int u = 0; u < 4; u++) d[s][u] = sqrtf(d[s][u]);
}

// Whether the library point of time t[u] lies outside the exclusion window. exclusion < 0: always.
__device__ __forceinline__ bool apart(const int4& t, int u, int now, int exclusion) {
    const int lag = (u == 0 ? t.x : u == 1 ? t.y : u == 2 ? t.z : t.w) - now;
    return max(lag, -lag) > exclusion;
}

// The fit does not depend on the scale of its weights, so with `rescale` the nearest usable point gets weight one and a
// large theta cannot underflow all of them. theta < 0: weights exp(-distance) without a scale.
extern "C" __global__ void weigh(
    const float4* __restrict__ lib,       // [n_x][n4][E], four library points per element
    const float* __restrict__ query,      // [n_x][n_q][E]
    const int4* __restrict__ lib_time,    // [n4]
    const int* __restrict__ query_time, float4* __restrict__ out,           // out [n_x][n_q][n4]
    int* __restrict__ bad, int n_lib, int n_q, int exclusion, float theta, int rescale)        // exclusion < 0: none
{
    const int n4 = (n_lib + 3) / 4, x = blockIdx.y, q0 = blockIdx.x * QT;
    const float4* p = lib + (size_t)x * n4 * E;
    float at[QT][E], total[QT], nearest[QT]; int now[QT], usable[QT];
#pragma unroll
    for (int s = 0; s < QT; s++) {
        const int q = min(q0 + s, n_q - 1);
        now[s] = query_time[q]; total[s] = 0; nearest[s] = INF; usable[s] = 0;
#pragma unroll
        for (int e = 0; e < E; e++) at[s][e] = query[((size_t)x * n_q + q) * E + e];
    }
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        float d[QT][4];
        distances(p + (size_t)j * E, at, d);
        const int4 t = lib_time[j];
#pragma unroll
        for (int s = 0; s < QT; s++)
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const bool real = 4 * j + u < n_lib, use = real && apart(t, u, now[s], exclusion);
                total[s] += real ? d[s][u] : 0.0f;                  // the mean counts excluded points too
                nearest[s] = use && d[s][u] < nearest[s] ? d[s][u] : nearest[s];
                usable[s] |= use;
            }
    }
    __shared__ float part[3][QT][32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
#pragma unroll
    for (int s = 0; s < QT; s++) {
#pragma unroll
        for (int w = 16; w; w >>= 1) {
            total[s] += __shfl_xor_sync(0xffffffffu, total[s], w);
            nearest[s] = fminf(nearest[s], __shfl_xor_sync(0xffffffffu, nearest[s], w));
            usable[s] |= __shfl_xor_sync(0xffffffffu, usable[s], w);
        }
        if (!lane) { part[0][s][warp] = total[s]; part[1][s][warp] = nearest[s]; part[2][s][warp] = usable[s]; }
    }
    __syncthreads();
    float rate[QT];
#pragma unroll
    for (int s = 0; s < QT; s++) {
        float sum = 0, low = INF, some = 0;
        for (int w = 0; w < warps; w++) { sum += part[0][s][w]; low = fminf(low, part[1][s][w]); some += part[2][s][w]; }
        if (some == 0) *bad = 1;
        const float mean = sum / n_lib;
        rate[s] = theta < 0 ? -2.0f : -2.0f * theta / (mean < 1e-12f ? 1e-12f : mean);          // squared weights; NaN stays
        nearest[s] = rescale && low < INF ? low : 0.0f;
    }
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        float d[QT][4];
        distances(p + (size_t)j * E, at, d);
        const int4 t = lib_time[j];
#pragma unroll
        for (int s = 0; s < QT; s++) {
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const float w = expf((d[s][u] - nearest[s]) * rate[s]);
                d[s][u] = 4 * j + u < n_lib && apart(t, u, now[s], exclusion) ? w : 0.0f;
            }
            float4 o; o.x = d[s][0]; o.y = d[s][1]; o.z = d[s][2]; o.w = d[s][3];
            if (q0 + s < n_q) out[((size_t)x * n_q + q0 + s) * n4 + j] = o;
        }
    }
}

// Cholesky on A scaled to a unit diagonal. A column that earlier ones already span, such as one that never changes, is
// left out: predictions do not need it. Everything is interleaved, [entry][system].
extern "C" __global__ void solve(
    double* __restrict__ a,               // [F][n], the upper triangle by rows
    double* __restrict__ work,            // [2 (E + 1)][n]
    const float* __restrict__ query,      // [n][E]
    float* __restrict__ out,              // [n][E + 1]
    int n)
{
    const int f = E + 1;
    const size_t me = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (me >= n) return;
#define A(i, j) a[(size_t)((i) * f - (i) * ((i) - 1) / 2 + (j) - (i)) * n + me]                   // i <= j
#define SCALE(i) work[(size_t)(i) * n + me]
#define Z(i) work[(size_t)(f + (i)) * n + me]
    for (int i = 0; i < f; i++) { const double d = A(i, i); SCALE(i) = d > 0 || d != d ? 1 / sqrt(d) : 0; }
    for (int i = 0; i < f; i++) {
        const double si = SCALE(i);
        double d = A(i, i) * si * si, s = (i ? (double)query[me * E + i - 1] : 1.0) * si;
        for (int k = 0; k < i; k++) { const double v = A(k, i); d -= v * v; s -= v * Z(k); }
        d = d <= RANK_TOL ? 0 : 1 / sqrt(d);
        for (int j = i + 1; j < f; j++) {
            double v = A(i, j) * si * SCALE(j);
            for (int k = 0; k < i; k++) v -= A(k, i) * A(k, j);
            A(i, j) = v * d;
        }
        A(i, i) = d;
        Z(i) = s * d;
    }
    for (int i = f - 1; i >= 0; i--) {
        double s = Z(i);
        for (int k = i + 1; k < f; k++) s -= A(i, k) * Z(k);
        s *= A(i, i);
        Z(i) = s;
        out[me * f + i] = (float)(s * SCALE(i));
    }
}

extern "C" __global__ void project(
    const float4* __restrict__ lib,       // [n_x][n4][E]
    const float* __restrict__ z,          // [n_x][n_q][E + 1]
    float4* __restrict__ table,           // [n_x][n_q][n4]
    int n4, int n_q)
{
    const int x = blockIdx.y, q0 = blockIdx.x * QT;
    const float4* p = lib + (size_t)x * n4 * E;
    float c[QT][E + 1];
#pragma unroll
    for (int s = 0; s < QT; s++)
#pragma unroll
        for (int e = 0; e <= E; e++) c[s][e] = z[((size_t)x * n_q + min(q0 + s, n_q - 1)) * (E + 1) + e];
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        float h[QT][4];
#pragma unroll
        for (int e = 0; e < E; e++) {
            const float4 l = p[(size_t)j * E + e];
#pragma unroll
            for (int s = 0; s < QT; s++) {
                const float w = c[s][e + 1];
                h[s][0] = (e ? h[s][0] : c[s][0]) + w * l.x; h[s][1] = (e ? h[s][1] : c[s][0]) + w * l.y;
                h[s][2] = (e ? h[s][2] : c[s][0]) + w * l.z; h[s][3] = (e ? h[s][3] : c[s][0]) + w * l.w;
            }
        }
#pragma unroll
        for (int s = 0; s < QT; s++) {
            if (q0 + s >= n_q) break;
            float4* to = table + ((size_t)x * n_q + q0 + s) * n4 + j;
            float4 v = *to;
            v.x *= h[s][0]; v.y *= h[s][1]; v.z *= h[s][2]; v.w *= h[s][3];
            *to = v;
        }
    }
}

extern "C" __global__ void score(
    const float* __restrict__ pred,       // [n_x][n_q][n_y]
    const float* __restrict__ truth,      // [n_q][n_y], less the column means
    const float* __restrict__ mean,       // [n_y]
    double* __restrict__ sums,            // [parts][3][n_x][n_y]
    int n_x, int n_q, int n_y, int part)  // part: queries per block
{
    const int x = blockIdx.x, y = blockIdx.y * blockDim.x + threadIdx.x, c = blockIdx.z;
    if (y >= n_y) return;
    const int q1 = min(n_q, (c + 1) * part);
    const float m = mean[y];
    double A = 0, AA = 0, AB = 0;
    for (int q = c * part; q < q1;) {
        const int stop = min(q1, q + 256);    // float32 inside a run of 256 queries, float64 across runs
        float a = 0, aa = 0, ab = 0;
        for (; q < stop; q++) {
            const float v = pred[((size_t)x * n_q + q) * n_y + y] - m;
            a += v; aa += v * v; ab += v * truth[(size_t)q * n_y + y];
        }
        A += a; AA += aa; AB += ab;
    }
    double* s = sums + (((size_t)c * 3) * n_x + x) * n_y + y;
    const size_t next = (size_t)n_x * n_y;
    s[0] = A; s[next] = AA; s[2 * next] = AB;
}
