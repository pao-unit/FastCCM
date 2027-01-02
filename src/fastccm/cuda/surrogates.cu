// Surrogate tests. Scores come from the kernels in simplex.cu; these make the surrogates and count their scores.
//   surrogates : random phases for the spectra of the targets
//   tally      : adds the scores of a batch of surrogates to the counts and moments of every pair
//
// Random numbers are a function of their place: Philox4x32-10 (Salmon et al. 2011) turns the numbers of a surrogate, a
// target and a frequency into random bits. A surrogate is therefore the same in whichever batch it is made.
struct Bits { unsigned at[4]; };

__device__ __forceinline__ Bits philox(Bits c, unsigned k0, unsigned k1) {
#pragma unroll
    for (int i = 0; i < 10; i++) {
        const unsigned long long a = 0xD2511F53ull * c.at[0], b = 0xCD9E8D57ull * c.at[2];
        c = {{(unsigned)(b >> 32) ^ c.at[1] ^ k0, (unsigned)b, (unsigned)(a >> 32) ^ c.at[3] ^ k1, (unsigned)a}};
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return c;
}

// A thread sets four frequencies of one surrogate.
extern "C" __global__ void surrogates(
    const float2* __restrict__ spectrum,  // [n_y][n_f]
    float2* __restrict__ out,             // [n_sets][n_y][n_f]
    int length, int n_f,                  // of a target, and of its spectrum
    int n_y, int first_y, int n_sets, int first_set, int key0, int key1)
{
    const size_t me = (size_t)blockIdx.x * blockDim.x + threadIdx.x, groups = (n_f + 3) / 4, column = me / groups;
    if (column >= (size_t)n_sets * n_y) return;
    const int y = column % n_y, set = column / n_y, group = me % groups;
    const int n_random = (length - 1) / 2;   // the mean and, for an even length, the highest frequency keep their phase
    const Bits bits = philox(
        {{(unsigned)group, (unsigned)(first_y + y), (unsigned)(first_set + set), (unsigned)length}}, key0, key1);
    for (int i = 0; i < 4; i++) {
        const int f = 4 * group + i;
        if (f >= n_f) break;
        float2 v = spectrum[(size_t)y * n_f + f];
        if (f >= 1 && f <= n_random) {
            float s, c; sincospif(bits.at[i] * 0x1p-31f, &s, &c);
            const float re = v.x * c - v.y * s; v.y = v.x * s + v.y * c; v.x = re;
        }
        out[column * n_f + f] = v;
    }
}

// The first library gives the score of a pair. If there are others, the score less their mean is its convergence.
extern "C" __global__ void tally(
    const float* __restrict__ scores,     // [n_sets][n_y][n_libs][n_x]
    const float* __restrict__ observed,   // [n_y][n_libs][n_x]
    double* __restrict__ totals,          // [1 or 2][3][n_y][n_x]: surrogates at least as good, sum, sum of squares
    int n_sets, int n_y, int n_libs, int n_x, int lower_is_better)
{
    const size_t me = (size_t)blockIdx.x * blockDim.x + threadIdx.x, pairs = (size_t)n_y * n_x;
    if (me >= pairs) return;
    const int stats = n_libs > 1 ? 2 : 1;
    const size_t start = (me / n_x * n_libs) * n_x + me % n_x;
    auto read = [&](const float* from, float* v) {
        v[0] = from[start];
        if (stats == 1) return;
        float others = 0;
        for (int i = 1; i < n_libs; i++) others += from[start + (size_t)i * n_x];
        v[1] = v[0] - others / (n_libs - 1);
    };
    float seen[2], v[2]; double sum[2] = {0, 0}, squares[2] = {0, 0}; int count[2] = {0, 0};
    read(observed, seen);
    for (int set = 0; set < n_sets; set++) {
        read(scores + (size_t)set * n_libs * pairs, v);
        for (int i = 0; i < stats; i++) {
            count[i] += !(lower_is_better ? v[i] > seen[i] : v[i] < seen[i]);   // a NaN counts, to be on the safe side
            sum[i] += v[i]; squares[i] += (double)v[i] * v[i];
        }
    }
    for (int i = 0; i < stats; i++) {
        double* to = totals + (size_t)i * 3 * pairs + me;
        to[0] += count[i]; to[pairs] += sum[i]; to[2 * pairs] += squares[i];
    }
}
