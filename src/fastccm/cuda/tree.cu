// The k nearest library points through a k-d tree, with the same result as `search` in simplex.cu.
//
// A tree is an order of the library in which 32 points (a leaf), 32 leaves (a group) and 32 groups (a top) each lie in
// a small box: see tree.py. The 32 threads of a warp take queries that lie close together and go through the boxes as
// one packet, each thread looking at one box of a group. A leaf is read only if it can hold a neighbor of the packet.
//
// Compiled for one value each of E, K and CAP, as in simplex.cu.
#define INF __int_as_float(0x7f800000)
#define TINY 1.17549435e-38f
#define ALL 0xffffffffu
#define LOW (1.0f - (E + 4) * 2.4e-7f)    // takes a little off distances to boxes, so that rounding never hides a neighbor
struct __align__(8) Nbr { float w; int row; };

// The K nearest points so far, ascending. Among equally far points the first rows win, as in a scan.
struct Best {
    float d[K]; int row[K];
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int i = 0; i < K; i++) { d[i] = INF; row[i] = 0; }   // row 0 exists, for queries that find nothing
    }
    __device__ __forceinline__ bool before(float v, int r, int i) const { return v < d[i] || (v == d[i] && r < row[i]); }
    __device__ __forceinline__ void add(float v, int r) {
        bool here = before(v, r, K - 1);
#pragma unroll
        for (int i = K - 1; i > 0; i--) {
            const bool shift = before(v, r, i - 1);
            row[i] = shift ? row[i - 1] : here ? r : row[i];
            d[i] = shift ? d[i - 1] : here ? v : d[i];
            here = shift;
        }
        if (here) { d[0] = v; row[0] = r; }
    }
};

__device__ __forceinline__ float gap(float2 side, float lo, float hi) { return fmaxf(fmaxf(side.x - hi, lo - side.y), 0.0f); }
__device__ __forceinline__ float warp_min(float v) {
#pragma unroll
    for (int i = 16; i; i >>= 1) v = fminf(v, __shfl_xor_sync(ALL, v, i));
    return v;
}
__device__ __forceinline__ float warp_max(float v) { return -warp_min(-v); }
__device__ __forceinline__ int warp_argmin(float v, int i) {
#pragma unroll
    for (int z = 16; z; z >>= 1) {
        const float v1 = __shfl_xor_sync(ALL, v, z); const int i1 = __shfl_xor_sync(ALL, i, z);
        if (v1 < v || (v1 == v && i1 < i)) { v = v1; i = i1; }
    }
    return i;
}

extern "C" __global__ void search_tree(
    const float4* __restrict__ points,    // [n_x][n_groups][32 leaves][8][E], four points per element
    const int* __restrict__ rows,         // [n_x][n_groups][32 leaves][32], of the points in the library
    const float2* __restrict__ boxes,     // [n_x][n_groups][E][32], lower and upper side of each leaf
    const float2* __restrict__ tops,      // [n_x][n_tops][E][32], the same of each group
    const int* __restrict__ sources,      // the ones to handle, out of n_x
    const float* __restrict__ query,      // [n_x][n_q][E]
    const int* __restrict__ order,        // [n_x][n_order], queries that lie close together next to each other
    const int* __restrict__ lib_time, const int* __restrict__ query_time,
    const int* __restrict__ nbrs,         // [n_x]
    Nbr* __restrict__ out,                // as in `search`, where this tree is for library size z
    int* __restrict__ bad,
    int* __restrict__ opened,             // [n_x], how many leaves were read, if this is a probe
    int n_groups, int n_tops, int n_x, int n_q, int n_order, int k_out, int exclusion, int by_query, int z, int n_sizes,
    int probe)                            // 0, or so many warps share the groups of a packet and only count
{
    const int x = sources[blockIdx.y], me = threadIdx.x % 32, warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int packet = probe ? warp / probe : warp, part = probe ? warp % probe : 0;
    if ((long long)packet * 32 >= n_order) return;         // the whole warp leaves
    points += (size_t)x * n_groups * 32 * 8 * E; rows += (size_t)x * n_groups * 32 * 32;
    boxes += (size_t)x * n_groups * E * 32; tops += (size_t)x * n_tops * E * 32;
    extern __shared__ Nbr wait[];         // [CAP][threads]. Candidates wait here, so that the warp sorts them in together
#define WAIT(i) wait[(i) * blockDim.x + threadIdx.x]
    // Threads without a query repeat the last one of the packet.
    const bool idle = packet * 32 + me >= n_order;
    const int q = order[(size_t)x * n_order + min(packet * 32 + me, n_order - 1)], now = query_time[q];
    float at[E], lo[E], hi[E]; int held = 0, count = 0; Best best; best.clear();
#pragma unroll
    for (int e = 0; e < E; e++) { at[e] = query[((size_t)x * n_q + q) * E + e]; lo[e] = warp_min(at[e]); hi[e] = warp_max(at[e]); }

    auto read = [&](int leaf) {
        const float4* p = points + (size_t)leaf * 8 * E;
        count++;
        for (int j = 0; j < 8; j++, p += E) {
            float d[4];
#pragma unroll
            for (int e = 0; e < E; e++) {
                const float4 l = p[e]; const float a = l.x - at[e], b = l.y - at[e], c = l.z - at[e], f = l.w - at[e];
                d[0] = e ? d[0] + a * a : a * a; d[1] = e ? d[1] + b * b : b * b;
                d[2] = e ? d[2] + c * c : c * c; d[3] = e ? d[3] + f * f : f * f;
            }
            const float bar = best.d[K - 1];
            if (fminf(fminf(d[0], d[1]), fminf(d[2], d[3])) <= bar)                                           // NaN never enters
#pragma unroll
                for (int u = 0; u < 4; u++)
                    if (d[u] <= bar) { Nbr f; f.w = d[u]; f.row = (leaf * 8 + j) * 4 + u; WAIT(held) = f; held++; }
            if (!__any_sync(ALL, held > CAP - 4) && j < 7) continue;
            for (int i = 0; i < held; i++) {
                const Nbr f = WAIT(i);
                if (!(f.w <= best.d[K - 1]) || !(f.w < INF)) continue;
                const int row = rows[f.row];
                if (exclusion >= 0) { const int lag = lib_time[row] - now; if (lag <= exclusion && -lag <= exclusion) continue; }
                best.add(f.w, row);
            }
            held = 0;
        }
    };
    auto apart = [&](const float2* box) { // the packet from the box of this thread
        float d = 0;
#pragma unroll
        for (int e = 0; e < E; e++) { const float g = gap(box[e * 32 + me], lo[e], hi[e]); d += g * g; }
        return box[me].x <= box[me].y ? d * LOW : INF;     // an empty box is far even from queries with missing values
    };
    auto centre = [&](const float2* box) {                 // the middle of the packet from the box of this thread
        float d = 0;
#pragma unroll
        for (int e = 0; e < E; e++) { const float m = 0.5f * (lo[e] + hi[e]), g = gap(box[e * 32 + me], m, m); d += g * g; }
        return box[me].x <= box[me].y ? d : INF;
    };
    auto near = [&](const float2* box) {  // which of 32 boxes some query may have a neighbor in
        const float d = apart(box);
        const float bar = warp_max(best.d[K - 1]);
        return __ballot_sync(ALL, d <= bar && d < INF);
    };

    // The leaf closest to the packet comes first, then the rest of its group: their points rule out most others.
    float least = INF; int home = 0;
    for (int t = 0; t < n_tops; t++) { const float d = centre(tops + (size_t)t * E * 32); if (d < least) { least = d; home = t * 32 + me; } }
    home = warp_argmin(least, home);
    const int first = warp_argmin(centre(boxes + (size_t)home * E * 32), me);
    read(home * 32 + first);
    auto visit = [&](int group) {
        if (probe && group != home && group % probe != part) return;
        const float2* box = boxes + (size_t)group * E * 32;
        unsigned int left = near(box);
        if (group == home) left &= ~(1u << first);
        const float m = group == home ? centre(box) : 0;
        while (left) {
            const int t = group == home ? warp_argmin(left >> me & 1 ? m : INF, left >> me & 1 ? me : 32 + me) : __ffs(left) - 1;
            left &= ~(1u << t);
            float d = 0;                  // this thread's query from that box
#pragma unroll
            for (int e = 0; e < E; e++) { const float g = gap(box[e * 32 + t], at[e], at[e]); d += g * g; }
            if (__any_sync(ALL, d * LOW <= best.d[K - 1])) read(group * 32 + t);
        }
    };
    visit(home);
    if (part) count = 0;                  // the first warp of the packet has counted these
    for (int t = 0; t < n_tops; t++) {
        unsigned int left = near(tops + (size_t)t * E * 32);
        if (t == home / 32) left &= ~(1u << home % 32);
        for (; left; left &= left - 1) visit(t * 32 + __ffs(left) - 1);
    }
    if (probe) { if (me == 0) atomicAdd(opened + x, count); return; }

    if (idle) return;
    const int k = nbrs[x];
    const size_t to = (size_t)z * n_x + x, step = by_query ? (size_t)n_sizes * n_x : 1;
    Nbr* o = out + (by_query ? (size_t)q * k_out * step + to : (to * n_q + q) * k_out);
    if (!(best.d[0] < INF)) *bad = 1;
    const float nearest = fmaxf(sqrtf(best.d[0]), TINY);
    float w[K], total = 0;
#pragma unroll
    for (int i = 0; i < K; i++) { w[i] = i < k ? expf(-sqrtf(best.d[i]) / nearest) : 0.0f; total += w[i]; }
#pragma unroll
    for (int i = 0; i < K; i++) { Nbr f; f.w = w[i] / total; f.row = w[i] > 0 ? best.row[i] : best.row[0]; o[i * step] = f; }
    if (k_out > K) { Nbr f; f.w = 0; f.row = best.row[0]; o[K * step] = f; }
}
