// Simplex cross mapping scored by a metric, in two kernels:
//   search  : a thread scans the library for its queries and keeps the k nearest points in registers.
//   predict : a thread predicts one target column for one source and adds the predictions to running sums.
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
    const float4* __restrict__ lib,       // [n_x][n4][E], four library points per element, padded with NaN
    const float* __restrict__ query,      // [n_x][n_q][E]
    const int* __restrict__ lib_time, const int* __restrict__ query_time,
    const int* __restrict__ nbrs,         // [n_x]
    const int* __restrict__ ends,         // [n_sizes], where each library size stops, in groups of four
    Nbr* __restrict__ out,                // [n_sizes][n_x][n_q][k_out]
    int* __restrict__ bad, int n4, int n_sizes, int n_x, int n_q, int k_out, int exclusion)   // exclusion < 0: none
{
    const int lanes = blockDim.x / SPLIT, lane = threadIdx.x % lanes, seg = threadIdx.x / lanes;
    const int x = blockIdx.y, q0 = (blockIdx.x * lanes + lane) * QT;
    if (q0 >= n_q) return;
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
    const float4* p = lib + ((size_t)x * n4 + j) * E;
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
        Nbr* o = out + (((size_t)z * n_x + x) * n_q + q0 + s) * k_out;
        if (!(best[s].d[0] < INF)) *bad = 1;
        const float nearest = fmaxf(sqrtf(best[s].d[0]), TINY);
        float w[K], total = 0;
#pragma unroll
        for (int i = 0; i < K; i++) { w[i] = i < k ? expf(-sqrtf(best[s].d[i]) / nearest) : 0.0f; total += w[i]; }
        // Slots without weight point at the nearest row, so a missing target elsewhere cannot leak in as 0 * NaN.
#pragma unroll
        for (int i = 0; i < K; i++) { Nbr f; f.w = w[i] / total; f.row = w[i] > 0 ? best[s].row[i] : best[s].row[0]; o[i] = f; }
        if (k_out > K) { Nbr f; f.w = 0; f.row = best[s].row[0]; o[K] = f; }
    }
    }
}

extern "C" __global__ void predict(
    const Nbr* __restrict__ nbr,          // [n_x][n_q][k_out], k_out even
    const int* __restrict__ nbrs,         // [n_x]
    const float* __restrict__ y_lib,      // [n_lib][stride]
    const float* __restrict__ y_query,    // [n_q][stride]
    const float* __restrict__ mean,       // [n_y], of the targets over all queries
    Kept* __restrict__ out, int n_x, int n_q, int n_y, int stride, int k_out,
    int part, int row, int first)         // part: queries per block. Predictions of query q go to place first + q
{
    const int x = blockIdx.x, y = blockIdx.y * blockDim.x + threadIdx.x, c = blockIdx.z;
    if (y >= n_y) return;
    const int q1 = min(n_q, (c + 1) * part);
    const float* col = y_lib + y;
    const int pairs = (nbrs[x] + 1) / 2;
    Sums sums; sums.clear();
    for (int q = c * part; q < q1;) {
        const int stop = min(q1, q + 256);
        for (; q < stop; q++) {
            const float4* n = (const float4*)(nbr + ((size_t)x * n_q + q) * k_out);
            float v = 0;
#define PAIR(i) { const float4 m = n[i]; v += m.x * col[(size_t)__float_as_int(m.y) * stride] + m.z * col[(size_t)__float_as_int(m.w) * stride]; }
            if (pairs == (K + 1) / 2) {           // all loads of a query are in flight together
#pragma unroll
                for (int i = 0; i < (K + 1) / 2; i++) PAIR(i)
            } else for (int i = 0; i < pairs; i++) PAIR(i)
#if KEEP == 3
            out[((size_t)x * n_y + y) * row + first + q] = v;
#else
            sums.add(v, y_query[(size_t)q * stride + y], mean[y]);
#endif
        }
        sums.flush();
    }
#if KEEP < 3
    sums.store(out + (((size_t)c * SUMS) * n_x + x) * n_y + y, (size_t)n_x * n_y);
#endif
}
