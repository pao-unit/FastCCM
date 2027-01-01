// Distance correlation between predictions and targets. With a[i][j] and b[i][j] the distances between samples i and j,
// it needs their row sums and the sum of a[i][j] b[i][j], see `_distance_correlations` in batches.py. No table of
// distances is stored: a thread takes four samples i and adds up their distances to all others.
//
// Compiled by NVRTC without any headers, for one value of
//   D : target dimensions, whose distances are taken together
extern "C" __global__ void dcorr(
    const float4* __restrict__ pred,      // [pairs][D][n4], four samples per element
    const float4* __restrict__ truth,     // [n_ts][D][n4]
    double* __restrict__ sums,            // [parts][6][pairs]
    int pairs, int n_ts, int n_q)         // pairs: for every source, all n_ts targets
{
    const int n4 = (n_q + 3) / 4, pair = blockIdx.x, me = blockIdx.y * blockDim.x + threadIdx.x;
    const float4* p = pred + (size_t)pair * D * n4;
    const float4* t = truth + (size_t)(pair % n_ts) * D * n4;
    double s[6] = {0, 0, 0, 0, 0, 0};     // sums over i of: a b, A B, A A, B B, A, B, where A and B are the row sums
    if (me < n4) {
        float4 pi[D], ti[D];
        double A[4] = {0, 0, 0, 0}, B[4] = {0, 0, 0, 0}, AB[4] = {0, 0, 0, 0};
#pragma unroll
        for (int e = 0; e < D; e++) { pi[e] = p[e * n4 + me]; ti[e] = t[e * n4 + me]; }
        for (int j = 0; j < n4;) {
            const int stop = min(n4, j + 16);                 // float32 inside a run of 64 samples, float64 across runs
            float a[4] = {0, 0, 0, 0}, b[4] = {0, 0, 0, 0}, ab[4] = {0, 0, 0, 0};
            for (; j < stop; j++) {
                float4 pj[D], tj[D];
#pragma unroll
                for (int e = 0; e < D; e++) { pj[e] = p[e * n4 + j]; tj[e] = t[e * n4 + j]; }
#define PART(v, u) ((u) == 0 ? (v).x : (u) == 1 ? (v).y : (u) == 2 ? (v).z : (v).w)
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    if (4 * j + u >= n_q) break;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        float x = 0, y = 0;
#pragma unroll
                        for (int e = 0; e < D; e++) {
                            const float f = PART(pi[e], i) - PART(pj[e], u), g = PART(ti[e], i) - PART(tj[e], u);
                            x = D == 1 ? fabsf(f) : x + f * f;
                            y = D == 1 ? fabsf(g) : y + g * g;
                        }
                        if (D > 1) { x = sqrtf(x); y = sqrtf(y); }
                        a[i] += x; b[i] += y; ab[i] += x * y;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) { A[i] += a[i]; B[i] += b[i]; AB[i] += ab[i]; }
        }
        for (int i = 0; i < 4 && 4 * me + i < n_q; i++) {
            s[0] += AB[i]; s[1] += A[i] * B[i]; s[2] += A[i] * A[i]; s[3] += B[i] * B[i]; s[4] += A[i]; s[5] += B[i];
        }
    }
    __shared__ double part[6][64];        // blocks have 64 threads
    for (int v = 0; v < 6; v++) part[v][threadIdx.x] = s[v];
    __syncthreads();
    if (threadIdx.x >= 6) return;
    double total = 0;
    for (int i = 0; i < blockDim.x; i++) total += part[threadIdx.x][i];
    sums[((size_t)blockIdx.y * 6 + threadIdx.x) * pairs + pair] = total;
}
