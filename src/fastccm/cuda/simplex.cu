// Simplex cross mapping scored by a metric:
//   search  : a thread scans the library for its queries and keeps the k nearest points in registers. See tree.cu for
//             another way to find them.
//   predict : a thread predicts four target columns for one source and adds the predictions to running sums.
//   predict_shared : the same for many sources, with a few columns of the library in shared memory.
// Distances are never stored, and predictions only for a metric that needs all of them at once: see keep.cu, which comes
// in front of this file.
//
// Compiled by NVRTC without any headers, for one value each of
//   E     : embedding width
//   K     : neighbors kept
//   QT    : queries per thread
//   SPLIT : parts of the library that the threads of a block share out
//   CAP   : candidates a thread collects before it sorts them in
#define INF __int_as_float(0x7f800000)
#define TINY 1.17549435e-38f              // the smallest normal float: keeps a zero distance from dividing by zero
struct __align__(8) Nbr { float w; int row; };

// The K smallest distances so far, ascending, in registers.
struct Best {
    float d[K]; int row[K];
    __device__ __forceinline__ void clear(float v) {
#pragma unroll
        for (int i = 0; i < K; i++) { d[i] = v; row[i] = 0; }
    }
    __device__ __forceinline__ void add(float v, int r) {
#pragma unroll
        for (int i = K - 1; i > 0; i--) {
            const bool shift = v < d[i - 1], here = v < d[i];
            row[i] = shift ? row[i - 1] : here ? r : row[i];
            d[i] = shift ? d[i - 1] : here ? v : d[i];
        }
        if (v < d[0]) { d[0] = v; row[0] = r; }
    }
};

// One thread carries QT queries, so that each library value it loads serves QT distances. With SPLIT > 1 the block's
// threads also share out the library and merge what they found; that is for calls with too few queries to fill the GPU.
extern "C" __global__ void search(
    const float4* __restrict__ lib,       // [sources][n4][E], four library points per element, padded with NaN
    const int* __restrict__ sources,      // the ones to scan, out of n_x
    const float* __restrict__ query,      // [n_x][n_q][E]
    const int* __restrict__ lib_time,     // [draws][4 * n4]
    const int* __restrict__ query_time,   // [draws][n_q]
    const int* __restrict__ nbrs,         // [n_x]
    const int* __restrict__ ends,         // [n_sizes], where each library size stops, in groups of four
    Nbr* __restrict__ out,                // [n_sizes][n_x][n_q][k_out], or if by_query [n_q][k_out][n_sizes][n_x]
    int* __restrict__ bad, int n4, int n_sizes, int n_x, int n_q, int k_out, int exclusion, int by_query,   // exclusion < 0: none
    int per_draw)                         // sources per random library, each with its own times
{
    const int lanes = blockDim.x / SPLIT, lane = threadIdx.x % lanes, seg = threadIdx.x / lanes;
    const int x = sources[blockIdx.y], q0 = (blockIdx.x * lanes + lane) * QT;
    if (q0 >= n_q) return;
    lib_time += (size_t)(x / per_draw) * 4 * n4; query_time += (size_t)(x / per_draw) * n_q;
    float at[QT][E]; int now[QT], held[QT]; Best best[QT];
    // Candidates wait in shared memory until some thread of the warp has no room, so that all of them insert together.
    // Inserting at once would stall 32 threads each time one of them finds something.
    extern __shared__ Nbr wait[];         // [QT][CAP][threads]
#define WAIT(s, i) wait[((s) * CAP + (i)) * blockDim.x + threadIdx.x]
#pragma unroll
    for (int s = 0; s < QT; s++) {
        const int q = min(q0 + s, n_q - 1);
        best[s].clear(q0 + s < n_q ? INF : -INF);           // a list of -INF takes nothing
        now[s] = query_time[q]; held[s] = 0;
#pragma unroll
        for (int e = 0; e < E; e++) at[s][e] = query[((size_t)x * n_q + q) * E + e];
    }
    const int k = nbrs[x];
    int j = (int)((long long)n4 * seg / SPLIT);
    const float4* p = lib + ((size_t)blockIdx.y * n4 + j) * E;
    for (int z = 0; z < n_sizes; z++) {   // sizes are nested prefixes: one scan, read off at each. SPLIT > 1 takes one size
    const int j1 = SPLIT > 1 ? (int)((long long)n4 * (seg + 1) / SPLIT) : ends[z];
    for (; j < j1; j++, p += E) {
        float d[QT][4];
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
            if (fminf(fminf(d[s][0], d[s][1]), fminf(d[s][2], d[s][3])) < best[s].d[K - 1])                   // NaN never enters
#pragma unroll
                for (int u = 0; u < 4; u++)
                    if (d[s][u] < best[s].d[K - 1]) { Nbr f; f.w = d[s][u]; f.row = 4 * j + u; WAIT(s, held[s]) = f; held[s]++; }
        int most = held[0];
#pragma unroll
        for (int s = 1; s < QT; s++) most = max(most, held[s]);
        if (!__any_sync(-1, most > CAP - 4) && j + 1 < j1) continue;
#pragma unroll
        for (int s = 0; s < QT; s++) {
            for (int i = 0; i < held[s]; i++) {
                const Nbr f = WAIT(s, i);
                if (!(f.w < best[s].d[K - 1])) continue;
                if (exclusion >= 0) { const int lag = lib_time[f.row] - now[s]; if (lag <= exclusion && -lag <= exclusion) continue; }
                best[s].add(f.w, f.row);
            }
            held[s] = 0;
        }
    }
#if SPLIT > 1
    __syncthreads();                      // the waiting lists of slower warps live in the same memory
    Nbr* found = wait;                    // [SPLIT][QT][K][lanes]
#pragma unroll
    for (int s = 0; s < QT; s++)
#pragma unroll
        for (int i = 0; i < K; i++) {
            Nbr f; f.w = best[s].d[i]; f.row = best[s].row[i]; found[((seg * QT + s) * K + i) * lanes + lane] = f;
        }
    __syncthreads();
    if (seg) return;
    for (int other = 1; other < SPLIT; other++)
#pragma unroll
        for (int s = 0; s < QT; s++)
            for (int i = 0; i < K; i++) {
                const Nbr f = found[((other * QT + s) * K + i) * lanes + lane];
                if (!(f.w < best[s].d[K - 1])) break;
                best[s].add(f.w, f.row);
            }
#endif
#pragma unroll
    for (int s = 0; s < QT; s++) {
        if (q0 + s >= n_q) break;
        const size_t at = (size_t)z * n_x + x, step = by_query ? (size_t)n_sizes * n_x : 1;
        Nbr* o = out + (by_query ? (q0 + s) * k_out * step + at : (at * n_q + q0 + s) * k_out);
        if (!(best[s].d[0] < INF)) *bad = 1;
        const float nearest = fmaxf(sqrtf(best[s].d[0]), TINY);
        float w[K], total = 0;
#pragma unroll
        for (int i = 0; i < K; i++) { w[i] = i < k ? expf(-sqrtf(best[s].d[i]) / nearest) : 0.0f; total += w[i]; }
        // Slots without weight point at the nearest row, so a missing target elsewhere cannot leak in as 0 * NaN.
#pragma unroll
        for (int i = 0; i < K; i++) { Nbr f; f.w = w[i] / total; f.row = w[i] > 0 ? best[s].row[i] : best[s].row[0]; o[i * step] = f; }
        if (k_out > K) { Nbr f; f.w = 0; f.row = best[s].row[0]; o[K * step] = f; }
    }
    }
}

#define PAIRS ((K + 1) / 2)
typedef union { float4 all; float at[4]; } Four;

// Sums of W target columns. They run in float32 and go to the float64 sums in `out` every 256 queries, which keeps
// float64 out of the registers.
template <int W> struct Run {
    float mean[W], s[SUMS][W];
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int i = 0; i < SUMS; i++)
#pragma unroll
            for (int j = 0; j < W; j++) s[i][j] = 0;
    }
    __device__ __forceinline__ void add(int j, float v, float t) {          // prediction and target
#if KEEP == 0
        v -= mean[j]; t -= mean[j]; s[0][j] += v; s[1][j] += v * v; s[2][j] += v * t;
#elif KEEP == 1
        s[0][j] += (v - t) * (v - t);
#elif KEEP == 2
        s[0][j] += fabsf(v - t);
#endif
    }
    __device__ __forceinline__ void flush(int j, double* to, size_t next, bool first) const {
#pragma unroll
        for (int i = 0; i < SUMS; i++) to[i * next] = first ? (double)s[i][j] : to[i * next] + s[i][j];
    }
};

// One thread predicts four neighboring columns, so that each neighbor it loads serves four predictions. `lanes` threads
// share a source and 4 * lanes columns.
extern "C" __global__ void predict(
    const Nbr* __restrict__ nbr,          // [n_x][n_q][k_out], k_out even
    const int* __restrict__ nbrs,         // [n_x]
    const float* __restrict__ y_lib,      // [draws][n_lib][stride], stride a multiple of 32
    const float* __restrict__ y_query,    // [draws][n_q][stride]
    const float* __restrict__ mean,       // [draws][n_y], of the targets over all queries
    Kept* __restrict__ out, int n_x, int n_q, int n_y, int stride, int k_out,
    int part, int lanes, int row, int first,   // part: queries per block. Predictions of query q go to place first + q.
                                               // part, row and first are multiples of four then
    int n_lib, int n_src, int per_draw)        // rows are [sizes][n_src], with per_draw sources per random library
{
    const int x = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes, c = blockIdx.z;
    const int y = (blockIdx.y * lanes + threadIdx.x % lanes) * 4;
    if (x >= n_x || y >= n_y) return;
    const size_t draw = x % n_src / per_draw;
    y_lib += draw * n_lib * stride; y_query += draw * n_q * stride; mean += draw * n_y;
    const int q1 = min(n_q, (c + 1) * part), pairs = (nbrs[x] + 1) / 2;
    const float4* n = (const float4*)(nbr + ((size_t)x * n_q + c * part) * k_out);
    const float4* lib = (const float4*)(y_lib + y);
    auto next = [&](float* v) {           // the predictions of the next query
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = 0;
        auto add = [&](const float4 m) {
            Four a, b;
            a.all = lib[(size_t)__float_as_int(m.y) * (stride / 4)]; b.all = lib[(size_t)__float_as_int(m.w) * (stride / 4)];
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] += m.x * a.at[j] + m.z * b.at[j];
        };
        if (pairs == PAIRS) {             // all loads of a query are in flight together
            float4 m[PAIRS];
#pragma unroll
            for (int i = 0; i < PAIRS; i++) m[i] = n[i];
#pragma unroll
            for (int i = 0; i < PAIRS; i++) add(m[i]);
        } else for (int i = 0; i < pairs; i++) add(n[i]);
        n += k_out / 2;
    };
#if KEEP == 3
    // Four queries are stored at a time: single values for so many columns at once would not stay in the cache until
    // their neighbors come.
    Four kept[4];
    for (int q = c * part; q < q1; q += 4) {
#pragma unroll
        for (int i = 0; i < 4; i++) if (q + i < q1) {
            float v[4]; next(v);
#pragma unroll
            for (int j = 0; j < 4; j++) kept[j].at[i] = v[j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) if (y + j < n_y) *(float4*)(out + ((size_t)x * n_y + y + j) * row + first + q) = kept[j].all;
    }
#else
    const float4* truth = (const float4*)(y_query + (size_t)c * part * stride + y);
    Run<4> run; run.clear();
#pragma unroll
    for (int j = 0; j < 4; j++) run.mean[j] = y + j < n_y ? mean[y + j] : 0;
    for (int q = c * part; q < q1;) {
        const int start = q, stop = min(q1, q + 256);
        for (; q < stop; q++, truth += stride / 4) {
            float v[4]; next(v);
            Four t; t.all = *truth;
#pragma unroll
            for (int j = 0; j < 4; j++) run.add(j, v[j], t.at[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (y + j < n_y) run.flush(j, out + (((size_t)c * SUMS) * n_x + x) * n_y + y + j, (size_t)n_x * n_y, start == c * part);
        run.clear();
    }
#endif
}

#if KEEP < 3
// The same sums for many sources and a library short enough to keep 8 * lanes of its columns in shared memory, where a
// block predicts them for blockDim.x / lanes sources.
extern "C" __global__ void predict_shared(
    const Nbr* __restrict__ nbr,          // [n_q][k_out][n_x]
    const float* __restrict__ y_lib, const float* __restrict__ y_query, const float* __restrict__ mean,
    double* __restrict__ out, int n_x, int n_q, int n_y, int stride, int k_out, int part, int lanes, int n_lib)
{
    extern __shared__ float4 tile[];      // [n_lib][wide]
    const int wide = 2 * lanes, c = blockIdx.y, source = threadIdx.x / lanes, x = blockIdx.z * (blockDim.x / lanes) + source;
    const float4* from = (const float4*)y_lib + blockIdx.x * wide;
    for (int i = threadIdx.x; i < n_lib * wide; i += blockDim.x) tile[i] = from[(size_t)(i / wide) * (stride / 4) + i % wide];
    __syncthreads();
    if (x >= n_x) return;
    // A thread has two groups of four columns. Every other source starts with the second one, for other memory banks.
    const int lane = threadIdx.x % lanes, at[2] = {lane + (source & 1) * lanes, lane + (~source & 1) * lanes};
    const int q1 = min(n_q, (c + 1) * part);
    const Nbr* n = nbr + (size_t)c * part * k_out * n_x + x;
    const float4* truth = (const float4*)(y_query + (size_t)c * part * stride) + blockIdx.x * wide;
    Run<8> run; run.clear(); int y[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { y[j] = (blockIdx.x * wide + at[j / 4]) * 4 + j % 4; run.mean[j] = y[j] < n_y ? mean[y[j]] : 0; }
    for (int q = c * part; q < q1;) {
        const int start = q, stop = min(q1, q + 256);
        for (; q < stop; q++, truth += stride / 4) {
            float v[8]; Nbr m[2 * PAIRS];
#pragma unroll
            for (int j = 0; j < 8; j++) v[j] = 0;
#pragma unroll
            for (int i = 0; i < 2 * PAIRS; i++) { m[i] = *n; n += n_x; }
#pragma unroll
            for (int i = 0; i < 2 * PAIRS; i += 2)
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    Four a, b; a.all = tile[m[i].row * wide + at[g]]; b.all = tile[m[i + 1].row * wide + at[g]];
#pragma unroll
                    for (int j = 0; j < 4; j++) v[4 * g + j] += m[i].w * a.at[j] + m[i + 1].w * b.at[j];
                }
#pragma unroll
            for (int g = 0; g < 2; g++) {
                Four t; t.all = truth[at[g]];
#pragma unroll
                for (int j = 0; j < 4; j++) run.add(4 * g + j, v[4 * g + j], t.at[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (y[j] < n_y) run.flush(j, out + (((size_t)c * SUMS) * n_x + x) * n_y + y[j], (size_t)n_x * n_y, start == c * part);
        run.clear();
    }
}
#endif
