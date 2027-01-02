// What the kernels keep of their predictions. Compiled in front of simplex.cu and smap.cu, for one value of
//   KEEP : 0 the sums a correlation needs, 1 the sum of squared errors, 2 of absolute errors, 3 every prediction
#define SUMS (KEEP == 0 ? 3 : 1)
#if KEEP == 3
typedef float Kept;                       // [n_x][n_y][row], one value per query
#else
typedef double Kept;                      // [parts][SUMS][n_x][n_y]
#endif

struct Sums {                             // float32 inside a run of queries, float64 across runs
    double total[SUMS]; float run[SUMS];
    __device__ __forceinline__ void clear() { for (int i = 0; i < SUMS; i++) { total[i] = 0; run[i] = 0; } }
    __device__ __forceinline__ void add(float v, float t, float mean) {     // prediction, target, and the target's mean
#if KEEP == 0
        v -= mean; t -= mean;
        run[0] += v; run[1] += v * v; run[2] += v * t;
#elif KEEP == 1
        run[0] += (v - t) * (v - t);
#else
        run[0] += fabsf(v - t);
#endif
    }
    __device__ __forceinline__ void flush() { for (int i = 0; i < SUMS; i++) { total[i] += run[i]; run[i] = 0; } }
    __device__ __forceinline__ void store(double* to, size_t next) const { for (int i = 0; i < SUMS; i++) to[i * next] = total[i]; }
};

#if KEEP < 3
// Scores from the sums over all queries, as in `_scores_from_sums` of utils/fused_scores.py. One pass, with no large
// intermediate tables of float64.
extern "C" __global__ void finish(
    const double* __restrict__ sums,      // [parts][SUMS][rows][n_y][D]
    const double* __restrict__ truth,     // [2][draws][n_y][D], sums of the targets and of their squares around the same mean
    float* __restrict__ out,              // [D, or 1 for NRMSE][n_y][rows]
    int parts, int rows, int n_y, int D, int n_q, int metric,
    int n_src, int per_draw)              // rows are [sizes][n_src], with per_draw sources per random library
{
    enum { CORR, MSE, RMSE, MAE, NRMSE };
    const size_t me = (size_t)blockIdx.x * blockDim.x + threadIdx.x, all = (size_t)rows * n_y * D;
    const int together = metric == NRMSE ? D : 1;             // dimensions scored as one
    if (me * together >= all) return;
    const size_t columns = (size_t)n_y * D, draw = me * together / columns % n_src / per_draw, draws = (n_src + per_draw - 1) / per_draw;
    truth += draw * columns;
    double error = 0, base = 0;
    for (int e = 0; e < together; e++) {
        const size_t at = me * together + e; const int y = at % columns;
        double s[SUMS];
#pragma unroll
        for (int i = 0; i < SUMS; i++) s[i] = 0;
        for (int c = 0; c < parts; c++)
#pragma unroll
            for (int i = 0; i < SUMS; i++) s[i] += sums[((size_t)c * SUMS + i) * all + at];
        const double b = truth[y], bb = truth[draws * columns + y], vb = bb - b * b / n_q;
#if KEEP == 0
        const double va = s[1] - s[0] * s[0] / n_q, r = (s[2] - s[0] * b / n_q) / sqrt(fmax(va, 0.0) * fmax(vb, 0.0) + 1e-12);
        error = va <= 0 || vb <= 0 ? __longlong_as_double(0x7ff8000000000000LL) : r > 1 ? 1 : r < -1 ? -1 : r;
#else
        error += s[0] / n_q / together; base += (vb < 0 ? 0 : vb) / n_q / together;
#endif
    }
    if (metric == RMSE) error = sqrt(error + 1e-12);
    if (metric == NRMSE) { const double r = sqrt(error + 1e-12) / (sqrt(base + 1e-12) + 1e-12); error = exp(-2 * r * r); }
    const size_t width = columns / together, column = me % width;
    const int dims = D / together;
    out[((column % dims) * n_y + column / dims) * rows + me / width] = (float)error;
}
#endif
