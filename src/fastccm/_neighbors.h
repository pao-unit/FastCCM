/*
 * The k nearest library points of a query, either from the distances to all of
 * them or through a k-d tree. Both find the same neighbours: among equally far
 * ones, those that come first in the library.
 *
 * The tree cuts the library at medians, each time along the dimension where the
 * points spread most, down to boxes of LEAF points. Only the boxes are kept, and
 * one around each GROUP of them that came from the same cuts. A query skips every
 * box farther away than the k-th neighbour it has so far.
 */
#ifndef FASTCCM_NEIGHBORS_H
#define FASTCCM_NEIGHBORS_H
#include "_kernel.h"

#define SCAN 32
#define LEAF 32
#define GROUP 16
#define MIN_TREE 512 /* library points that make a tree worth growing */
/* The share of boxes a query may open on average before comparing with all points is faster, as measured. */
#if defined(__aarch64__) || defined(_M_ARM64)
#define OPEN_LIMIT(dim) 0.6
#else
#define OPEN_LIMIT(dim) ((dim) <= 6 ? 0.2 : (dim) >= 20 ? 0.6 : 0.03 * (double)(dim))
#endif

enum { SEARCH_SCAN, SEARCH_AUTO, SEARCH_TREE };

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

typedef struct { float key; int32_t id; } Entry;

typedef struct {
    Py_ssize_t leaves, groups, wide; /* wide: groups rounded up to whole vectors */
    float *points;    /* [leaves][dim][LEAF] */
    float *boxes;     /* [groups][lowest, highest][dim][GROUP] */
    float *tops;      /* [lowest, highest][dim][wide], of each group */
    int32_t *ids;     /* [leaves][LEAF], library columns */
    long long *times; /* [leaves][LEAF] */
    char memory[1];
} Tree;

/* A source's trees: one for the points that each library size adds, NULL where those are scanned. */
typedef struct {
    Py_ssize_t dim, n_lib, n_sizes;
    Tree *trees[1];
} Forest;

/* Reorder p so that p[0..k) have the k smallest keys. Random pivots, so no order of the data is slow. */
static void split_at(Entry *p, Py_ssize_t n, Py_ssize_t k) {
    Py_ssize_t lo = 0, hi = n - 1;
    uint32_t random = 1;
    while (lo < hi) {
        float v[3], pivot;
        Py_ssize_t i, j;
        for (i = 0; i < 3; i++) {
            random = random * 1664525u + 1013904223u;
            v[i] = p[lo + (Py_ssize_t)(((uint64_t)random * (uint64_t)(hi - lo + 1)) >> 32)].key;
        }
        pivot = v[0] < v[1] ? (v[1] < v[2] ? v[1] : (v[0] < v[2] ? v[2] : v[0]))
                            : (v[0] < v[2] ? v[0] : (v[1] < v[2] ? v[2] : v[1]));
        for (i = lo, j = hi; i <= j;) {
            while (p[i].key < pivot) i++;
            while (p[j].key > pivot) j--;
            if (i <= j) { const Entry t = p[i]; p[i++] = p[j]; p[j--] = t; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return;
    }
}

/* Order the n entries so that each LEAF of them, and each GROUP of those, is a box of the tree. */
static void cut(Entry *p, Py_ssize_t n, const float *lib, Py_ssize_t n_lib, Py_ssize_t dim) {
    while (n > LEAF) {
        const Py_ssize_t leaves = (n + LEAF - 1) / LEAF, step = n > 256 ? n / 128 : 1;
        const Py_ssize_t left = LEAF * (leaves > GROUP ? (leaves / 2 + GROUP - 1) / GROUP * GROUP : leaves / 2);
        const float *along = lib;
        float most = -1.0f;
        Py_ssize_t e, i;
        for (e = 0; e < dim; e++) { /* a sample shows the spread well enough */
            const float *c = lib + e * n_lib;
            float low = INFINITY, high = -INFINITY;
            for (i = 0; i < n; i += step) {
                const float v = c[p[i].id];
                if (v < low) low = v;
                if (v > high) high = v;
            }
            if (high - low > most) { most = high - low; along = c; }
        }
        for (i = 0; i < n; i++) p[i].key = along[p[i].id];
        split_at(p, n, left);
        cut(p, left, lib, n_lib, dim);
        p += left;
        n -= left;
    }
}

/* The tree of the library columns [from, to), or NULL if out of memory. */
static Tree *grow(const float *lib, Py_ssize_t n_lib, Py_ssize_t dim, Py_ssize_t from, Py_ssize_t to,
                  const long long *lib_time) {
    Entry *p = malloc((size_t)(to - from) * sizeof(Entry));
    Tree *tree;
    Py_ssize_t n = 0, leaves, groups, wide, i, e, l;
    char *at;
    if (!p) return NULL;
    for (i = from; i < to; i++) { /* a point with a missing or infinite value is nobody's neighbour */
        int finite = 1;
        for (e = 0; e < dim; e++) finite &= fabsf(lib[e * n_lib + i]) <= FLT_MAX;
        p[n].id = (int32_t)i;
        n += finite;
    }
    cut(p, n, lib, n_lib, dim);
    leaves = (n + LEAF - 1) / LEAF;
    groups = (leaves + GROUP - 1) / GROUP;
    wide = (groups + 15) / 16 * 16;
    tree = malloc(sizeof *tree + 64 + (size_t)(leaves * LEAF * (dim * 4 + 12) + (groups * GROUP + wide) * 2 * dim * 4));
    if (!tree) { free(p); return NULL; }
    tree->leaves = leaves; tree->groups = groups; tree->wide = wide;
    at = (char *)(((uintptr_t)tree->memory + 63) & ~(uintptr_t)63);
    tree->points = (float *)at;     at += leaves * dim * LEAF * 4;
    tree->boxes = (float *)at;      at += groups * 2 * dim * GROUP * 4;
    tree->tops = (float *)at;       at += wide * 2 * dim * 4;
    tree->times = (long long *)at;  at += leaves * LEAF * 8;
    tree->ids = (int32_t *)at;
    for (i = 0; i < leaves * LEAF; i++) {
        tree->ids[i] = i < n ? p[i].id : p[0].id; /* the rest of the last box is NaN below */
        tree->times[i] = lib_time[tree->ids[i]];
    }
    for (i = 0; i < wide * dim; i++) { tree->tops[i] = INFINITY; tree->tops[wide * dim + i] = -INFINITY; }
    for (l = 0; l < groups * GROUP; l++) {
        for (e = 0; e < dim; e++) {
            const float *c = lib + e * n_lib;
            float *box = tree->boxes + (l / GROUP * 2 * dim + e) * GROUP + l % GROUP;
            float *top = tree->tops + e * wide + l / GROUP;
            float low = INFINITY, high = -INFINITY;
            for (i = l * LEAF; l < leaves && i < (l + 1) * LEAF; i++) {
                const float v = i < n ? c[p[i].id] : NAN;
                tree->points[(l * dim + e) * LEAF + i % LEAF] = v;
                if (v < low) low = v;
                if (v > high) high = v;
            }
            box[0] = low;
            box[dim * GROUP] = high;
            if (low < top[0]) top[0] = low;
            if (high > top[wide * dim]) top[wide * dim] = high;
        }
    }
    free(p);
    return tree;
}

static void fell(Forest *forest) {
    Py_ssize_t s;
    if (!forest) return;
    for (s = 0; s < forest->n_sizes; s++) free(forest->trees[s]);
    free(forest);
}

/* The trees of a source, for libraries of its first sizes[s] columns. NULL if out of memory. */
static Forest *plant(const float *lib, Py_ssize_t n_lib, Py_ssize_t dim, const long long *sizes, Py_ssize_t n_sizes,
                     const long long *lib_time, int search) {
    Forest *forest = calloc(1, sizeof *forest + (size_t)n_sizes * sizeof(Tree *));
    Py_ssize_t s, from = 0;
    if (!forest) return NULL;
    forest->dim = dim; forest->n_lib = n_lib; forest->n_sizes = n_sizes;
    for (s = 0; s < n_sizes; s++) {
        const Py_ssize_t to = (Py_ssize_t)sizes[s];
        if (to - from >= (search == SEARCH_TREE ? 1 : MIN_TREE)) {
            forest->trees[s] = grow(lib, n_lib, dim, from, to, lib_time);
            if (!forest->trees[s]) { fell(forest); return NULL; }
        }
        from = to;
    }
    return forest;
}

/* Merge a leaf's points into the ascending running k nearest. */
INLINE void open_leaf(const Tree *tree, Py_ssize_t leaf, const float *RESTRICT q, Py_ssize_t dim,
                      long long query_time, long long exclusion,
                      Py_ssize_t k, float *RESTRICT best, Py_ssize_t *RESTRICT where) {
    const int32_t *ids = tree->ids + leaf * LEAF;
    const long long *times = tree->times + leaf * LEAF;
    const float bar = best[k - 1];
    float d[LEAF];
    Py_ssize_t t, p;
    int any = 0;
    distances(tree->points + leaf * LEAF * dim, LEAF, q, dim, LEAF, d);
    for (t = 0; t < LEAF; t++) any |= d[t] <= bar;
    if (!any) return;
    for (t = 0; t < LEAF; t++) {
        const float v = d[t];
        const Py_ssize_t id = ids[t];
        long long lag;
        if (!(v <= best[k - 1]) || !(v < INFINITY) || (v == best[k - 1] && id > where[k - 1])) continue;
        lag = times[t] - query_time;
        if (lag <= exclusion && -lag <= exclusion) continue;
        for (p = k - 1; p > 0 && (best[p - 1] > v || (best[p - 1] == v && where[p - 1] > id)); p--) {
            best[p] = best[p - 1];
            where[p] = where[p - 1];
        }
        best[p] = v;
        where[p] = id;
    }
}

/* Squared distances from q to n boxes, a little low so that rounding never hides a neighbour. */
INLINE void box_distances(const float *RESTRICT low, const float *RESTRICT high, Py_ssize_t stride,
                          const float *RESTRICT q, Py_ssize_t dim, Py_ssize_t n, float *RESTRICT d) {
    const float slack = 1.0f - (float)(dim + 4) * 2.4e-7f;
    Py_ssize_t e, i;
    for (i = 0; i < n; i++) d[i] = 0.0f;
    for (e = 0; e < dim; e++) {
        const float *RESTRICT a = low + e * stride, *RESTRICT b = high + e * stride;
        const float v = q[e];
        for (i = 0; i < n; i++) {
            float below = a[i] - v, above = v - b[i], out;
            out = below > above ? below : above;
            out = out > 0.0f ? out : 0.0f;
            d[i] += out * out;
        }
    }
    for (i = 0; i < n; i++) d[i] *= slack;
}

/*
 * Merge the tree's points into the ascending running k nearest. Returns how many
 * boxes that took. `near` is work space for tree->wide floats.
 */
INLINE Py_ssize_t search_tree(const Tree *tree, const float *RESTRICT q, Py_ssize_t dim, long long query_time,
                              long long exclusion, Py_ssize_t k, float *RESTRICT near,
                              float *RESTRICT best, Py_ssize_t *RESTRICT where) {
    Py_ssize_t g, t, e, opened = 0, nearest = -1;
    float least = INFINITY;
    /* Such a query has no neighbours, and a NaN would hide that empty boxes are empty. */
    for (e = 0; e < dim; e++) if (!(fabsf(q[e]) <= FLT_MAX)) return 0;
    box_distances(tree->tops, tree->tops + tree->wide * dim, tree->wide, q, dim, tree->wide, near);
    for (g = 0; g < tree->wide; g++) if (near[g] < least) { least = near[g]; nearest = g; }
    if (nearest < 0) return 0;
    for (g = -1; g < tree->groups; g++) { /* the nearest group first: its points rule out most others */
        const Py_ssize_t group = g < 0 ? nearest : g;
        const float *boxes = tree->boxes + group * 2 * dim * GROUP;
        float d[GROUP];
        if (g == nearest || !(near[group] <= best[k - 1])) continue;
        box_distances(boxes, boxes + dim * GROUP, GROUP, q, dim, GROUP, d);
        if (g < 0) { /* and in it the nearest box first */
            Py_ssize_t first = 0;
            for (t = 1; t < GROUP; t++) if (d[t] < d[first]) first = t;
            open_leaf(tree, group * GROUP + first, q, dim, query_time, exclusion, k, best, where);
            opened++;
            d[first] = INFINITY;
        }
        for (t = 0; t < GROUP; t++) {
            if (!(d[t] <= best[k - 1]) || !(d[t] < INFINITY)) continue;
            open_leaf(tree, group * GROUP + t, q, dim, query_time, exclusion, k, best, where);
            opened++;
        }
    }
    return opened;
}
#endif
