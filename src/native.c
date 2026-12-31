/* Inner loops which OpenCV and numpy can only do in many small steps. Built on first use by native.py. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* One glyph, given as distances to its outline, drawn into out where it is darker.
   m maps glyph to canvas. Canvas pixels l..r, t..d may be touched. Beyond the glyph the distance is border. */
static void draw_glyph(const float *restrict field, int fstride, int fw, int fh, const double *m, float border, float gain, float add,
                       int inside, float *restrict out, int stride, int l, int t, int r, int d)
{
    double det = m[0] * m[4] - m[1] * m[3];
    if (det == 0 || r <= l || d <= t)
        return;
    double a = m[4] / det, b = -m[1] / det, c = -m[3] / det, e = m[0] / det;
    double u0 = -a * m[2] - b * m[5], v0 = -c * m[2] - e * m[5];
    for (int y = t; y < d; y++) {
        double ub = b * y + u0, vb = e * y + v0;
        /* Only the part of the row which falls on the glyph. */
        double lo = l, hi = r - 1;
        double k[2] = {a, c}, o[2] = {ub, vb}, top[2] = {fw, fh};
        for (int i = 0; i < 2; i++) {
            if (fabs(k[i]) < 1e-12) {
                if (o[i] <= -1 || o[i] >= top[i])
                    hi = lo - 1;
                continue;
            }
            double p = (-1 - o[i]) / k[i], q = (top[i] - o[i]) / k[i];
            if (p > q) { double s = p; p = q; q = s; }
            if (p > lo) lo = p;
            if (q < hi) hi = q;
        }
        /* On an almost level line the ends of a row beside the glyph lie further away than an int can hold. */
        if (!(hi >= lo - 2))
            continue;
        int x0 = (int)fmax(l, floor(lo)), x1 = (int)fmin(r - 1, ceil(hi));
        float *restrict row = out + (size_t)y * stride;
        float af = (float)a, cf = (float)c;
        if (inside) {
            /* Every neighbour exists, so the whole row can be done in one go. */
            float us = (float)(ub + a * x0), vs = (float)(vb + c * x0);
            for (int x = 0; x <= x1 - x0; x++) {
                float u = us + af * x + 1, v = vs + cf * x + 1;
                u = u < 0 ? 0 : u > fw + 0.999f ? fw + 0.999f : u;
                v = v < 0 ? 0 : v > fh + 0.999f ? fh + 0.999f : v;
                int i = (int)u, j = (int)v, k = (j - 1) * fstride + i - 1;
                float fu = u - i, fv = v - j;
                float up = field[k] + fu * (field[k + 1] - field[k]);
                float down = field[k + fstride] + fu * (field[k + fstride + 1] - field[k + fstride]);
                float s = (up + fv * (down - up)) * gain + add;
                s = s < 0 ? 0 : s > 1 ? 1 : s;
                row[x0 + x] = s > row[x0 + x] ? s : row[x0 + x];
            }
            continue;
        }
        for (int x = x0; x <= x1; x++) {
            float u = (float)(ub + a * x0) + af * (x - x0), v = (float)(vb + c * x0) + cf * (x - x0);
            int i = (int)floorf(u), j = (int)floorf(v);
            float fu = u - i, fv = v - j;
            /* Inside, all four neighbours exist. */
            float p00, p01, p10, p11;
            if (i >= 0 && j >= 0 && i + 1 < fw && j + 1 < fh) {
                const float *f = field + (size_t)j * fstride + i;
                p00 = f[0]; p01 = f[1]; p10 = f[fstride]; p11 = f[fstride + 1];
            } else {
                int il = i >= 0 && i < fw, ir = i + 1 >= 0 && i + 1 < fw, jt = j >= 0 && j < fh, jb = j + 1 >= 0 && j + 1 < fh;
                p00 = il && jt ? field[(size_t)j * fstride + i] : border;
                p01 = ir && jt ? field[(size_t)j * fstride + i + 1] : border;
                p10 = il && jb ? field[(size_t)(j + 1) * fstride + i] : border;
                p11 = ir && jb ? field[(size_t)(j + 1) * fstride + i + 1] : border;
            }
            float up = p00 + fu * (p01 - p00), down = p10 + fu * (p11 - p10);
            float s = (up + fv * (down - up)) * gain + add;
            s = s < 0 ? 0 : s > 1 ? 1 : s;
            if (s > row[x])
                row[x] = s;
        }
    }
}

static inline __attribute__((always_inline)) float misfit(const float *restrict im1, const float *restrict t1, const float *restrict w1,
                           const float *restrict im2, const float *restrict t2, const float *restrict w2,
                           int stride, int size, const int *restrict order, float limit, int ties, float *first)
{
    float sum = 0, one = 0;
    for (int k = 0; k < size && (sum < limit || (ties && sum == limit)); k++) {
        int j = order[k];
        const float *restrict p = im1 + (size_t)j * stride, *restrict q = im2 + (size_t)j * stride;
        const float *restrict a = t1 + j * size, *restrict b = t2 + j * size;
        const float *restrict v = w1 + j * size, *restrict w = w2 + j * size;
        float s = 0, r = 0;
        for (int i = 0; i < size; i++) {
            float d = p[i] - a[i], e = q[i] - b[i];
            s += v[i] * d * d;
            r += w[i] * e * e;
        }
        one += s;
        sum += s + r;
    }
    *first = one;
    return sum;
}

static inline __attribute__((always_inline)) float misfit_one(const float *restrict im1, const float *restrict t1, const float *restrict w1,
                           int stride, int size, const int *restrict order, float limit, int ties, float *first)
{
    float sum = 0;
    for (int k = 0; k < size && (sum < limit || (ties && sum == limit)); k++) {
        int j = order[k];
        const float *restrict p = im1 + (size_t)j * stride;
        const float *restrict a = t1 + j * size;
        const float *restrict v = w1 + j * size;
        float s = 0;
        for (int i = 0; i < size; i++) {
            float d = p[i] - a[i];
            s += v[i] * d * d;
        }
        sum += s;
    }
    *first = sum;
    return sum;
}

typedef struct {
    int which;
    int r0, r1, c0, c1;
    double tsum;
    double share;
} MaskedBlk;

static inline __attribute__((always_inline)) int reject_masked(
    const double *const *restrict ra_arr, const double *const *restrict rb_arr,
    int x, const MaskedBlk *restrict blks, int nblks, float best)
{
    double lim = ((double)best + 0.01) * (1.0 / 0.9995);
    double acc = 0.0;
    for (int k = 0; k < nblks; k++) {
        const MaskedBlk *b = blks + k;
        const double *ra = ra_arr[k], *rb = rb_arr[k];
        int x0 = x + b->c0, x1 = x + b->c1;
        double diff = (rb[x1] - rb[x0] - ra[x1] + ra[x0]) - b->tsum;
        acc += diff * diff * b->share;
        if (acc > lim) return 1;
    }
    return 0;
}

/* Sums over everything above and to the left, one row and column more than the image has. */
static double *summed(const float *restrict im, int stride, int width, int height)
{
    /* Kept for the next search. Asking for so much memory every time takes as long as filling it. */
    static __thread double *all = NULL;
    static __thread size_t room = 0;
    size_t need = (size_t)(width + 1) * (height + 1);
    if (need > room) {
        free(all);
        all = malloc(sizeof(double) * need);
        room = all ? need : 0;
    }
    if (!all)
        return NULL;
    memset(all, 0, sizeof(double) * (width + 1));
    for (int y = 0; y < height; y++) {
        const float *restrict p = im + (size_t)y * stride;
        const double *restrict up = all + (size_t)y * (width + 1);
        double *restrict o = all + (size_t)(y + 1) * (width + 1), sum = 0;
        o[0] = 0;
        for (int x = 0; x < width; x++) {
            sum += p[x];
            o[x + 1] = up[x + 1] + sum;
        }
    }
    return all;
}

/* 3-stage cascaded lower bound (1x1 whole -> 2x2 quarters -> 4x4 subblocks).
   Returns 1 if definitely worse than `best`, 0 if candidate must be checked by misfit(). */
static inline __attribute__((always_inline)) int reject_patch(
    const double *restrict r0, const double *restrict r1, const double *restrict r2,
    const double *restrict r3, const double *restrict r4,
    int x, const int *c, double total_sum, double total_share,
    const double *restrict q_sum, const double *restrict q_share,
    const double *restrict blk_sum, const double *restrict blk_share, float best)
{
    int x0 = x, x2 = x + c[2], x4 = x + c[4];
    double s00 = r0[x0], s04 = r0[x4], s40 = r4[x0], s44 = r4[x4];
    double dt = (s44 - s40 - s04 + s00) - total_sum;
    double lim = ((double)best + 0.01) * (1.0 / 0.9995);
    if (dt * dt * total_share > lim) return 1;
    /* Stage 2: 2x2 quarters (5 more loads). */
    double s02 = r0[x2], s20 = r2[x0], s22 = r2[x2], s24 = r2[x4], s42 = r4[x2];
    double p = (s22 - s20 - s02 + s00) - q_sum[0];
    double q = (s24 - s22 - s04 + s02) - q_sum[1];
    double r = (s42 - s40 - s22 + s20) - q_sum[2];
    double s = (s44 - s42 - s24 + s22) - q_sum[3];
    if (p * p * q_share[0] + q * q * q_share[1] + r * r * q_share[2] + s * s * q_share[3] > lim) return 1;
    /* Stage 3: 4x4 subblocks. */
    int x1 = x + c[1], x3 = x + c[3];
    double acc = 0.0;
    const double *rows[5] = {r0, r1, r2, r3, r4};
    for (int bi = 0; bi < 4; bi++) {
        const double *ta = rows[bi], *tb = rows[bi + 1];
        double a0 = tb[x0] - ta[x0], a1 = tb[x1] - ta[x1], a2 = tb[x2] - ta[x2], a3 = tb[x3] - ta[x3], a4 = tb[x4] - ta[x4];
        double d0 = (a1 - a0) - blk_sum[bi * 4 + 0];
        double d1 = (a2 - a1) - blk_sum[bi * 4 + 1];
        double d2 = (a3 - a2) - blk_sum[bi * 4 + 2];
        double d3 = (a4 - a3) - blk_sum[bi * 4 + 3];
        acc += d0 * d0 * blk_share[bi * 4 + 0] + d1 * d1 * blk_share[bi * 4 + 1]
             + d2 * d2 * blk_share[bi * 4 + 2] + d3 * d3 * blk_share[bi * 4 + 3];
    }
    return acc > lim;
}

/* The place in two images where two patches fit best together, by weighted squared difference.
   allowed marks the corners which may be used. first gets the cost of the first image alone.
   If pre_all is non-NULL, it is a precomputed integral image (doubles, stride pre_stride) aligned at (0, 0). */
static inline __attribute__((always_inline)) double search(const float *restrict im1, const float *restrict t1, const float *restrict w1,
                  const float *restrict im2, const float *restrict t2, const float *restrict w2,
                  int stride, int size, const uint8_t *restrict allowed, int astride, int rows, int cols,
                  const double *pre_all1, int pre_stride1, const double *pre_all2, int pre_stride2,
                  int *where, double *first)
{
    float best = INFINITY, one;
    int order[256], n = 0;
    MaskedBlk mblks[32];
    int nmblks = 0;
    where[0] = where[1] = -1;
    if (size > 256)
        return best;
    int width = cols + size - 1, height = rows + size - 1;
    int same = size >= 4 && w1[0] > 0;
    for (int k = 1; k < size * size && same; k++)
        same = w1[k] == w1[0];
    int has_w2 = 0;
    for (int k = 0; k < size * size; k++) {
        if (w2[k] > 0.0f) { has_w2 = 1; break; }
    }
    /* Keep the exact original row summation order so float32 sums match bit for bit. */
    for (int gap = 8; gap; gap /= 2)
        for (int j = gap == 8 ? 0 : gap; j < size; j += gap == 8 ? 8 : 2 * gap)
            order[n++] = j;
    const double *all = NULL;
    int istride = width + 1;
    int cut[5] = {0, size / 4, size / 2, (3 * size) / 4, size};
    double total_sum = 0.0, total_share = 0.0;
    double q_sum[4] = {0}, q_share[4] = {0};
    double blk_sum[16] = {0}, blk_share[16] = {0};
    if (same) {
        if (pre_all1) {
            all = pre_all1;
            istride = pre_stride1;
        } else {
            all = summed(im1, stride, width, height);
            istride = width + 1;
        }
        if (all) {
            for (int bi = 0; bi < 4; bi++) {
                int rlen = cut[bi + 1] - cut[bi];
                for (int bj = 0; bj < 4; bj++) {
                    int clen = cut[bj + 1] - cut[bj];
                    double s = 0.0;
                    for (int j = cut[bi]; j < cut[bi + 1]; j++)
                        for (int i = cut[bj]; i < cut[bj + 1]; i++)
                            s += t1[j * size + i];
                    blk_sum[bi * 4 + bj] = s;
                    blk_share[bi * 4 + bj] = (double)w1[0] / (double)(rlen * clen);
                    q_sum[2 * (bi >= 2) + (bj >= 2)] += s;
                    total_sum += s;
                }
            }
            int h0 = cut[2], h1 = size - h0;
            q_share[0] = (double)w1[0] / (double)(h0 * h0);
            q_share[1] = (double)w1[0] / (double)(h0 * h1);
            q_share[2] = (double)w1[0] / (double)(h1 * h0);
            q_share[3] = (double)w1[0] / (double)(h1 * h1);
            total_share = (double)w1[0] / (double)(size * size);
        }
    } else if (size >= 4 && (pre_all1 || pre_all2)) {
        /* Exact Cauchy-Schwarz lower bound over every pure 4x4 subblock of w1 or w2. */
        for (int bi = 0; bi < 4; bi++) {
            int r0 = cut[bi], r1 = cut[bi + 1], rlen = r1 - r0;
            for (int bj = 0; bj < 4; bj++) {
                int c0 = cut[bj], c1 = cut[bj + 1], clen = c1 - c0;
                double area = (double)(rlen * clen);
                if (pre_all2) {
                    float min_w2 = INFINITY;
                    double s2 = 0.0;
                    for (int j = r0; j < r1; j++) {
                        for (int i = c0; i < c1; i++) {
                            float wv = w2[j * size + i];
                            if (wv < min_w2) min_w2 = wv;
                            s2 += t2[j * size + i];
                        }
                    }
                    if (min_w2 > 0.0f) {
                        mblks[nmblks++] = (MaskedBlk){1, r0, r1, c0, c1, s2, (double)min_w2 / area};
                    }
                }
                if (pre_all1) {
                    float min_w1 = INFINITY;
                    double s1 = 0.0;
                    for (int j = r0; j < r1; j++) {
                        for (int i = c0; i < c1; i++) {
                            float wv = w1[j * size + i];
                            if (wv < min_w1) min_w1 = wv;
                            s1 += t1[j * size + i];
                        }
                    }
                    if (min_w1 > 0.0f) {
                        mblks[nmblks++] = (MaskedBlk){0, r0, r1, c0, c1, s1, (double)min_w1 / area};
                    }
                }
            }
        }
        /* Heaviest blocks first so rejection triggers on the first few lookups. */
        for (int i = 1; i < nmblks; i++) {
            MaskedBlk key = mblks[i];
            int j = i - 1;
            while (j >= 0 && mblks[j].share < key.share) { mblks[j + 1] = mblks[j]; j--; }
            mblks[j + 1] = key;
        }
    }
    /* A coarse look finds a good place early. Most others can then be dropped before touching im1/im2. */
    for (int pass = 0; pass < 2; pass++) {
        int step = pass ? 1 : 5;
        for (int y = 0; y < rows; y += step) {
            const uint8_t *arow = allowed + (size_t)y * astride;
            const double *r0 = NULL, *r1 = NULL, *r2 = NULL, *r3 = NULL, *r4 = NULL;
            const double *mra[32], *mrb[32];
            if (all) {
                r0 = all + (size_t)(y + cut[0]) * istride;
                r1 = all + (size_t)(y + cut[1]) * istride;
                r2 = all + (size_t)(y + cut[2]) * istride;
                r3 = all + (size_t)(y + cut[3]) * istride;
                r4 = all + (size_t)(y + cut[4]) * istride;
            }
            for (int k = 0; k < nmblks; k++) {
                const double *ma = mblks[k].which ? pre_all2 : pre_all1;
                int mst = mblks[k].which ? pre_stride2 : pre_stride1;
                mra[k] = ma + (size_t)(y + mblks[k].r0) * mst;
                mrb[k] = ma + (size_t)(y + mblks[k].r1) * mst;
            }
            int y5 = (y % 5 == 0);
            for (int x = 0; x < cols; x += step) {
                if (!arow[x])
                    continue;
                if (pass && y5 && (x % 5 == 0))
                    continue;
                if (all && reject_patch(r0, r1, r2, r3, r4, x, cut, total_sum, total_share,
                                        q_sum, q_share, blk_sum, blk_share, best))
                    continue;
                if (nmblks && isfinite(best) &&
                    reject_masked(mra, mrb, x, mblks, nmblks, best))
                    continue;
                size_t at = (size_t)y * stride + x;
                /* Of equal places the first counts. */
                int ties = y < where[0] || (y == where[0] && x < where[1]);
                if (best == 0 && !ties) {
                    if (pass)
                        goto done;
                    continue;
                }
                float sum = has_w2
                    ? misfit(im1 + at, t1, w1, im2 + at, t2, w2, stride, size, order, best, ties, &one)
                    : misfit_one(im1 + at, t1, w1, stride, size, order, best, ties, &one);
                if (sum < best || (ties && sum == best)) {
                    best = sum;
                    where[0] = y;
                    where[1] = x;
                    *first = one;
                }
            }
        }
    }
done:
    return best;
}

double best_patch_ex2(const float *im1, const float *t1, const float *w1, const float *im2, const float *t2, const float *w2,
                      int stride, int size, const uint8_t *allowed, int astride, int rows, int cols,
                      const double *pre_all1, int pre_stride1, const double *pre_all2, int pre_stride2,
                      int *where, double *first)
{
    /* The sizes in use, so that the compiler can unroll their loops. */
    if (size == 16)
        return search(im1, t1, w1, im2, t2, w2, stride, 16, allowed, astride, rows, cols,
                      pre_all1, pre_stride1, pre_all2, pre_stride2, where, first);
    if (size == 26)
        return search(im1, t1, w1, im2, t2, w2, stride, 26, allowed, astride, rows, cols,
                      pre_all1, pre_stride1, pre_all2, pre_stride2, where, first);
    return search(im1, t1, w1, im2, t2, w2, stride, size, allowed, astride, rows, cols,
                  pre_all1, pre_stride1, pre_all2, pre_stride2, where, first);
}

double best_patch_ex(const float *im1, const float *t1, const float *w1, const float *im2, const float *t2, const float *w2,
                     int stride, int size, const uint8_t *allowed, int astride, int rows, int cols,
                     const double *pre_all, int pre_stride, int *where, double *first)
{
    return best_patch_ex2(im1, t1, w1, im2, t2, w2, stride, size, allowed, astride, rows, cols,
                          pre_all, pre_stride, NULL, 0, where, first);
}

double best_patch(const float *im1, const float *t1, const float *w1, const float *im2, const float *t2, const float *w2,
                  int stride, int size, const uint8_t *allowed, int astride, int rows, int cols, int *where, double *first)
{
    return best_patch_ex(im1, t1, w1, im2, t2, w2, stride, size, allowed, astride, rows, cols, NULL, 0, where, first);
}

/* For every pixel the move of guide, in the given order, whose surroundings fit page best.
   padded is guide with reach pixels more on every side. A later move has to win by half a level. */
int best_move(const uint8_t *restrict page, const uint8_t *restrict padded, int width, int height, int reach,
              const int *restrict moves, int count, uint8_t *restrict moved, uint16_t *restrict best)
{
    enum { R = 7, TOP = 120 };
    int wide = width + 2 * R, pw = width + 2 * reach;
    uint8_t *diff = malloc((size_t)wide * height);
    uint16_t *col = malloc(sizeof(uint16_t) * wide), *two = malloc(sizeof(uint16_t) * wide);
    uint16_t *four = malloc(sizeof(uint16_t) * wide), *eight = malloc(sizeof(uint16_t) * wide);
    if (!diff || !col || !two || !four || !eight || width <= R || height <= R) {
        free(diff); free(col); free(two); free(four); free(eight);
        return 0;
    }
    #define ROW(y) (diff + (size_t)((y) < 0 ? -(y) : (y) >= height ? 2 * height - 2 - (y) : (y)) * wide)
    for (int m = 0; m < count; m++) {
        const uint8_t *g0 = padded + (size_t)moves[2 * m] * pw + moves[2 * m + 1];
        for (int y = 0; y < height; y++) {
            const uint8_t *restrict p = page + (size_t)y * width, *restrict g = g0 + (size_t)y * pw;
            uint8_t *restrict o = diff + (size_t)y * wide + R;
            for (int x = 0; x < width; x++) {
                uint8_t d = p[x] > g[x] ? p[x] - g[x] : g[x] - p[x];
                o[x] = d < TOP ? d : TOP;
            }
            for (int k = 1; k <= R; k++) {
                o[-k] = o[k];
                o[width - 1 + k] = o[width - 1 - k];
            }
        }
        memset(col, 0, sizeof(uint16_t) * wide);
        for (int y = -R; y <= R; y++) {
            const uint8_t *restrict r = ROW(y);
            for (int x = 0; x < wide; x++) col[x] += r[x];
        }
        for (int y = 0; y < height; y++) {
            int n = wide;
            for (int x = 0; x < n - 1; x++) two[x] = col[x] + col[x + 1];
            for (int x = 0; x < n - 3; x++) four[x] = two[x] + two[x + 2];
            for (int x = 0; x < n - 7; x++) eight[x] = four[x] + four[x + 4];
            const uint8_t *restrict g = g0 + (size_t)y * pw;
            uint16_t *restrict b = best + (size_t)y * width;
            uint8_t *restrict o = moved + (size_t)y * width;
            for (int x = 0; x < width; x++) {
                uint16_t s = eight[x] + four[x + 8] + two[x + 12] + col[x + 14];
                /* 112.5 is half a level over 15 x 15 pixels. */
                int win = m == 0 || s + 112 < b[x];
                b[x] = win ? s : b[x];
                o[x] = win ? g[x] : o[x];
            }
            if (y + 1 < height) {
                const uint8_t *restrict in = ROW(y + 1 + R), *restrict gone = ROW(y - R);
                for (int x = 0; x < wide; x++) col[x] += in[x] - gone[x];
            }
        }
    }
    free(diff); free(col); free(two); free(four); free(eight);
    return 1;
}

static inline __attribute__((always_inline)) void shrink(const float *restrict in, float *restrict out, int w, int h, int scale)
{
    float share = 1.0f / (scale * scale);
    for (int y = 0; y < h; y++) {
        float *restrict o = out + (size_t)y * w;
        memset(o, 0, sizeof(float) * w);
        for (int j = 0; j < scale; j++) {
            const float *restrict c = in + ((size_t)y * scale + j) * w * scale;
            for (int x = 0; x < w; x++)
                for (int i = 0; i < scale; i++)
                    o[x] += c[x * scale + i] * share;
        }
    }
}

/* One field of distances, moved by m and drawn at the fine scale. */
void draw_field(const float *field, int fw, int fh, const double *m, double border, double gain, double add,
                int height, int width, int scale, float *canvas, float *out)
{
    memset(canvas, 0, sizeof(float) * height * scale * width * scale);
    draw_glyph(field, fw, fw, fh, m, (float)border, (float)gain, (float)add, 0, canvas, width * scale, 0, 0,
               width * scale, height * scale);
    if (scale == 3)
        shrink(canvas, out, width, height, 3);
    else
        shrink(canvas, out, width, height, scale);
}

/* A word of glyphs on one baseline. p is x, y, x scale, y scale, slant, extra weight, baseline slope.
   shifts holds dx, dy, stretch and rise of every glyph, or is null. Only the window is drawn.
   canvas has room for the window at the fine scale. */
void draw_word(const float *const *fields, const int *widths, const int *heights, const double *left, const double *top,
               int count, const double *p, const double *shifts, int only, int pad, int height, int width, int scale,
               const int *window, float *restrict canvas, float *restrict out)
{
    int wy = window[0], wx = window[1], h = window[2] - wy, w = window[3] - wx, stride = w * scale;
    memset(canvas, 0, sizeof(float) * stride * h * scale);
    for (int i = 0; i < count; i++) {
        if (only >= 0 && i != only)
            continue;
        double dx = 0, dy = 0, stretch = 1, rise = 1;
        if (shifts) {
            dx = shifts[4 * i]; dy = shifts[4 * i + 1]; stretch = shifts[4 * i + 2]; rise = shifts[4 * i + 3];
        }
        int fw = widths[i], fh = heights[i];
        double sx = p[2] * stretch, sy = p[3] * rise, skew = p[4], slope = p[6];
        /* Stretch a letter about its centre, without moving its neighbours. */
        dx += p[2] * (1 - stretch) * (left[i] + fw / 2.0);
        dy += p[3] * (1 - rise) * (top[i] + fh / 2.0);
        double a = p[0] + dx + sx * left[i] - skew * sy * top[i], b = p[1] + dy + sy * top[i] + slope * sx * left[i];
        double lo = fmin(a, a - skew * sy * fh), hi = fmax(a, a - skew * sy * fh) + sx * fw;
        int l = (int)fmax(0, floor(lo)), r = (int)fmin(width, ceil(hi));
        int t = (int)fmax(0, floor(fmin(b, b + slope * sx * fw)));
        int d = (int)fmin(height, ceil(fmax(b, b + slope * sx * fw) + sy * fh));
        if (l < wx) l = wx;
        if (t < wy) t = wy;
        if (r > wx + w) r = wx + w;
        if (d > wy + h) d = wy + h;
        if (r <= l || d <= t)
            continue;
        double half = (scale - 1) / 2.0;
        double m[6] = {sx * scale, -skew * sy * scale, (a - wx) * scale + half,
                       slope * sx * scale, sy * scale, (b - wy) * scale + half};
        double thin = fmin(sx, sy), gain = thin * scale, add = p[5] * scale + 0.5;
        /* The rim of a field lies pad from the ink, so most of it can leave no mark at all. */
        int trim = (int)floor(0.9 * pad - 2 - add / gain);
        if (trim < 0) trim = 0;
        if (2 * trim >= fw || 2 * trim >= fh) trim = 0;
        m[2] += m[0] * trim + m[1] * trim;
        m[5] += m[3] * trim + m[4] * trim;
        draw_glyph(fields[i] + (size_t)trim * fw + trim, fw, fw - 2 * trim, fh - 2 * trim, m, -99, (float)gain, (float)add, trim > 1,
                  canvas, stride, (l - wx) * scale, (t - wy) * scale, (r - wx) * scale, (d - wy) * scale);
    }
    if (scale == 1)
        memcpy(out, canvas, sizeof(float) * w * h);
    else if (scale == 2)
        shrink(canvas, out, w, h, 2);
    else
        shrink(canvas, out, w, h, scale);
}

/* Dilation by a shape whose rows are single runs about its centre. reach has their half widths, -1 for none. */
int grow_round(const uint8_t *restrict in, uint8_t *restrict out, int width, int height, const int *restrict reach, int radius)
{
    uint8_t *far = malloc((size_t)width * height);
    if (!far)
        return 0;
    /* How far the next marked pixel of the same row is. */
    for (int y = 0; y < height; y++) {
        const uint8_t *restrict a = in + (size_t)y * width;
        uint8_t *restrict f = far + (size_t)y * width;
        int d = 255;
        for (int x = 0; x < width; x++) {
            d = a[x] ? 0 : d < 255 ? d + 1 : 255;
            f[x] = d;
        }
        d = 255;
        for (int x = width - 1; x >= 0; x--) {
            d = a[x] ? 0 : d < 255 ? d + 1 : 255;
            if (d < f[x]) f[x] = d;
        }
    }
    memset(out, 0, (size_t)width * height);
    for (int y = 0; y < height; y++) {
        uint8_t *restrict o = out + (size_t)y * width;
        for (int k = -radius; k <= radius; k++) {
            int s = reach[k + radius];
            if (s < 0 || y + k < 0 || y + k >= height)
                continue;
            const uint8_t *restrict f = far + (size_t)(y + k) * width;
            uint8_t limit = s;
            for (int x = 0; x < width; x++)
                o[x] |= f[x] <= limit;
        }
    }
    free(far);
    return 1;
}

typedef float v4 __attribute__((vector_size(16)));
typedef float v4u __attribute__((vector_size(16), aligned(4)));

/* One look of the ECC alignment: sums over all pixels of the wanted picture whose place in the other one is known.

   cells holds four numbers for every pixel of the other picture: its value, its two slopes and whether it is known.
   n is 2 for a shift, 6 for an affine warp and 8 for a homography. out gets, in this order: the count, the sums of I, T, II, TT, IT,
   then for every parameter the sums of J, JI, JT, then the upper triangle of JJ. */
void ecc_sums(const float *want, int h, int w, const float *cells, int sh, int sw, const double *m, int n, double *out) {
    static __thread float *tls_room = NULL;
    static __thread size_t tls_cap = 0;
    int tri = n * (n + 1) / 2, count = 6 + 3 * n + tri;
    size_t step = ((size_t)w + 15) / 16 * 16;
    size_t need = step * 11 + 64;
    if (need > tls_cap) {
        free(tls_room);
        tls_room = aligned_alloc(64, ((sizeof(float) * need + 63) / 64) * 64);
        tls_cap = tls_room ? need : 0;
    }
    float *room = tls_room;
    if (!room) return;
    float *I = room, *T = I + step, *K = T + step, *J[8];
    for (int k = 0; k < n; k++) J[k] = K + step * (k + 1);
    memset(out, 0, sizeof(double) * count);
    for (int y = 0; y < h; y++) {
        int used = 0;
        double ax = m[1] * y + m[2], ay = m[4] * y + m[5], az = m[7] * y + m[8];
        for (int x = 0; x < w; x++) {
            double den = n == 8 ? 1.0 / (m[6] * x + az) : 1.0;
            double px = (m[0] * x + ax) * den, py = (m[3] * x + ay) * den;
            if (!(px >= 0 && py >= 0 && px < sw - 1 && py < sh - 1)) continue;
            int ix = (int)px, iy = (int)py;
            float fx = (float)(px - ix), fy = (float)(py - iy);
            const float *a = cells + 4 * ((size_t)iy * sw + ix), *b = a + 4 * (size_t)sw;
            const float *near = (fy < 0.5f ? a : b) + (fx < 0.5f ? 0 : 4);
            if (near[3] == 0) continue;
            v4 top = *(const v4u *)a + (*(const v4u *)(a + 4) - *(const v4u *)a) * fx;
            v4 low = *(const v4u *)b + (*(const v4u *)(b + 4) - *(const v4u *)b) * fx;
            v4 c = top + (low - top) * fy;
            I[used] = c[0]; T[used] = want[(size_t)y * w + x];
            float gx = c[1], gy = c[2], X = x, Y = y;
            if (n == 8) {
                float d = den, gxd = gx * d, gyd = gy * d, t = -(float)px * gxd - (float)py * gyd;
                J[0][used] = gxd * X; J[1][used] = gyd * X; J[2][used] = t * X;
                J[3][used] = gxd * Y; J[4][used] = gyd * Y; J[5][used] = t * Y;
                J[6][used] = gxd; J[7][used] = gyd;
            } else if (n == 2) {
                J[0][used] = gx; J[1][used] = gy;
            } else {
                J[0][used] = gx * X; J[1][used] = gy * X; J[2][used] = gx * Y; J[3][used] = gy * Y;
                J[4][used] = gx; J[5][used] = gy;
            }
            used++;
        }
        if (!used) continue;
        float i = 0, t = 0, ii = 0, tt = 0, it = 0;
        for (int x = 0; x < used; x++) { i += I[x]; t += T[x]; ii += I[x] * I[x]; tt += T[x] * T[x]; it += I[x] * T[x]; }
        out[0] += used; out[1] += i; out[2] += t; out[3] += ii; out[4] += tt; out[5] += it;
        double *o = out + 6;
        for (int k = 0; k < n; k++) {
            float s = 0, si = 0, st = 0; const float *a = J[k];
            for (int x = 0; x < used; x++) { s += a[x]; si += a[x] * I[x]; st += a[x] * T[x]; }
            *o++ += s; *o++ += si; *o++ += st;
        }
        for (int k = 0; k < n; k++) for (int q = k; q < n; q++) {
            float s = 0; const float *a = J[k], *b = J[q];
            for (int x = 0; x < used; x++) s += a[x] * b[x];
            *o++ += s;
        }
    }
}

static int mirrored(int i, int n)
{
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

static void gauss_kernel(double sigma, float *k, int *reach_out);
static void blur_with_kernel(const float *restrict in, float *restrict out, int w, int h,
                             const float *restrict k, int reach, float *restrict room);

/* Helper: word_look using caller-provided scratch buffers (no malloc/free). */
static void word_look_work(const float *const *fields, const int *widths, const int *heights,
                           const double *left, const double *top, int count, int pad,
                           int height, int width, int scale, const int *window, const double *p,
                           const int *near, const float *want, int points, float *f,
                           const double *steps, double f_scale, double *g, double *G,
                           float *canvas, float *J, int have_drawn)
{
    int h = window[2] - window[0], w = window[3] - window[1];
    size_t size = (size_t)w * h;
    float *drawn = canvas + size * scale * scale, *soft = drawn + size, *room = soft + size;
    float kbase[64];
    int rbase;
    gauss_kernel(p[7], kbase, &rbase);
    if (!have_drawn)
        draw_word(fields, widths, heights, left, top, count, p, 0, -1, pad, height, width, scale, window, canvas, drawn);
    if (!steps) {
        blur_with_kernel(drawn, soft, w, h, kbase, rbase, room);
        for (int i = 0; i < points; i++) f[i] = soft[near[i]] - want[i];
        return;
    }
    float *one = J + 8 * (size_t)points, *weight = one + points;
    for (int k = 7; k >= 0; k--) {
        double q[8];
        memcpy(q, p, sizeof q);
        q[k] += steps[k];
        if (k < 7) {
            draw_word(fields, widths, heights, left, top, count, q, 0, -1, pad, height, width, scale, window, canvas, drawn);
            blur_with_kernel(drawn, soft, w, h, kbase, rbase, room);
        } else {
            float k7[64];
            int r7;
            gauss_kernel(q[7], k7, &r7);
            blur_with_kernel(drawn, soft, w, h, k7, r7, room);
        }
        float *to = J + (size_t)k * points, by = (float)(1.0 / steps[k]);
        for (int i = 0; i < points; i++) to[i] = (soft[near[i]] - want[i] - f[i]) * by;
    }
    for (int i = 0; i < points; i++) {
        float r = f[i] / (float)f_scale, o = 1.0f / sqrtf(1.0f + r * r), v = o - r * r * o * o * o;
        one[i] = o * f[i];
        weight[i] = v > 2.3e-16f ? v : 2.3e-16f;
    }
    for (int a = 0; a < 8; a++) {
        g[a] = 0;
        for (int b = 0; b < 8; b++) G[8 * a + b] = 0;
    }
    for (int from = 0; from < points; from += 512) {
        int to = from + 512 < points ? from + 512 : points;
        for (int a = 0; a < 8; a++) {
            const float *x = J + (size_t)a * points;
            float heavy[512], s = 0;
            for (int i = from; i < to; i++) { s += x[i] * one[i]; heavy[i - from] = x[i] * weight[i]; }
            g[a] += s;
            for (int b = a; b < 8; b++) {
                const float *y = J + (size_t)b * points;
                float t = 0;
                for (int i = from; i < to; i++) t += heavy[i - from] * y[i];
                G[8 * a + b] += t;
            }
        }
    }
    for (int a = 0; a < 8; a++)
        for (int b = 0; b < a; b++) G[8 * a + b] = G[8 * b + a];
}

/* How a blurred word differs from the print at the places near (in the window), for the parameters p: the seven of
   draw_word and the blur. With steps also what the fit needs next: the slopes g and their products G for the soft
   loss of width f_scale, from one small step in each parameter. */
void word_look_ex(const float *const *fields, const int *widths, const int *heights, const double *left, const double *top,
                  int count, int pad, int height, int width, int scale, const int *window, const double *p,
                  const int *near, const float *want, int points, float *f, const double *steps, double f_scale,
                  double *g, double *G, int reuse_drawn)
{
    static __thread float *wl_buf = NULL;
    static __thread size_t wl_cap = 0;
    int h = window[2] - window[0], w = window[3] - window[1];
    size_t size = (size_t)w * h;
    size_t cneed = size * scale * scale + 3 * size + (size_t)w + 200;
    size_t jneed = steps ? (size_t)points * 10 : 0;
    if (cneed + jneed > wl_cap) {
        free(wl_buf);
        wl_buf = malloc(sizeof(float) * (cneed + jneed));
        wl_cap = wl_buf ? (cneed + jneed) : 0;
        reuse_drawn = 0;
    }
    if (!wl_buf) return;
    word_look_work(fields, widths, heights, left, top, count, pad, height, width, scale, window, p,
                   near, want, points, f, steps, f_scale, g, G, wl_buf, wl_buf + cneed, reuse_drawn);
}

void word_look(const float *const *fields, const int *widths, const int *heights, const double *left, const double *top,
               int count, int pad, int height, int width, int scale, const int *window, const double *p,
               const int *near, const float *want, int points, float *f, const double *steps, double f_scale,
               double *g, double *G)
{
    word_look_ex(fields, widths, heights, left, top, count, pad, height, width, scale, window, p,
                 near, want, points, f, steps, f_scale, g, G, 0);
}

/* Exact half-pixel bilinear sample of a (ah x aw) at (x0 + half_x*0.5, y0 + half_y*0.5), border replicated,
   for the 9 subpixel moves of letter_check.fit. Writes the lowest-energy gap into out. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
void letter_fit(const float *restrict letter, const float *restrict print_, const float *restrict own,
                const float *restrict other, int h, int w, int ph, int pw, int x0, int y0, float *restrict out)
{
    double best = INFINITY;
    float *cur = malloc(sizeof(float) * (size_t)h * w);
    if (!cur) return;
    for (int hdy = -1; hdy <= 1; hdy++) {
        for (int hdx = -1; hdx <= 1; hdx++) {
            int ix = hdx < 0 ? x0 - 1 : x0;
            int iy = hdy < 0 ? y0 - 1 : y0;
            int fx = hdx != 0, fy = hdy != 0;
            float sum = 0.0f;
            for (int r = 0; r < h; r++) {
                int r0 = iy + r; if (r0 < 0) r0 = 0; else if (r0 >= ph) r0 = ph - 1;
                int r1 = iy + r + 1; if (r1 < 0) r1 = 0; else if (r1 >= ph) r1 = ph - 1;
                const float *pr0 = print_ + (size_t)r0 * pw, *pr1 = print_ + (size_t)r1 * pw;
                const float *or0 = other + (size_t)r0 * pw, *or1 = other + (size_t)r1 * pw;
                const float *lt = letter + (size_t)r * w, *ow = own + (size_t)r * w;
                float *dst = cur + (size_t)r * w;
                for (int c = 0; c < w; c++) {
                    int c0 = ix + c; if (c0 < 0) c0 = 0; else if (c0 >= pw) c0 = pw - 1;
                    int c1 = ix + c + 1; if (c1 < 0) c1 = 0; else if (c1 >= pw) c1 = pw - 1;
                    float pv, ov;
                    if (!fx && !fy) {
                        pv = pr0[c0]; ov = or0[c0];
                    } else if (!fy) {
                        pv = 0.5f * (pr0[c0] + pr0[c1]);
                        ov = 0.5f * (or0[c0] + or0[c1]);
                    } else if (!fx) {
                        pv = 0.5f * (pr0[c0] + pr1[c0]);
                        ov = 0.5f * (or0[c0] + or1[c0]);
                    } else {
                        pv = 0.25f * (pr0[c0] + pr0[c1] + pr1[c0] + pr1[c1]);
                        ov = 0.25f * (or0[c0] + or0[c1] + or1[c0] + or1[c1]);
                    }
                    float g = (lt[c] - pv) * ow[c] * (1.0f - ov);
                    dst[c] = g;
                    sum += g * g;
                }
            }
            if ((double)sum < best) {
                best = (double)sum;
                memcpy(out, cur, sizeof(float) * (size_t)h * w);
            }
        }
    }
    free(cur);
}

/* Floyd-Rivest / Hoare quickselect on float array a[0..n-1] so a[k] is the k-th smallest element. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static float qselect_f(float *a, size_t n, size_t k)
{
    size_t l = 0, r = n - 1;
    while (l < r) {
        size_t m = l + ((r - l) >> 1);
        float t;
        if (a[m] < a[l]) { t = a[m]; a[m] = a[l]; a[l] = t; }
        if (a[r] < a[l]) { t = a[r]; a[r] = a[l]; a[l] = t; }
        if (a[r] < a[m]) { t = a[r]; a[r] = a[m]; a[m] = t; }
        float pivot = a[m];
        size_t i = l, j = r;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                t = a[i]; a[i] = a[j]; a[j] = t;
                i++;
                if (j == 0) break;
                j--;
            }
        }
        if (k <= j) r = j;
        else if (k >= i) l = i;
        else break;
    }
    return a[k];
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static float median_f32(float *a, size_t n)
{
    size_t mid = n >> 1;
    if (n & 1) return qselect_f(a, n, mid);
    float v0 = qselect_f(a, n, mid - 1);
    float v1 = a[mid];
    for (size_t i = mid + 1; i < n; i++)
        if (a[i] < v1) v1 = a[i];
    return 0.5f * (v0 + v1);
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double percentile_f(float *a, size_t n, double p)
{
    double pos = p * (double)(n - 1);
    size_t lo = (size_t)floor(pos), hi = (size_t)ceil(pos);
    float v0 = qselect_f(a, n, lo);
    if (hi == lo) return (double)v0;
    float v1 = a[hi];
    for (size_t i = lo + 1; i < n; i++)
        if (a[i] < v1) v1 = a[i];
    return (double)v0 + (pos - (double)lo) * ((double)v1 - (double)v0);
}

/* Medians of b for each k in 4, 12, ..., 252 where |a - k| < 6 and count > min_count, else NaN.
   a and b are masked to bare pixels (length n). Each a[i] falls into at most 2 bins. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
void print_tones_medians(const float *restrict a, const float *restrict b, size_t n, int min_count, double *restrict out)
{
    size_t counts[32] = {0};
    for (size_t i = 0; i < n; i++) {
        float v = a[i];
        int j = (int)floorf((v - 4.0f) * 0.125f);
        if (j >= 0 && j < 32 && fabsf(v - (4.0f + 8.0f * j)) < 6.0f) counts[j]++;
        if (j + 1 >= 0 && j + 1 < 32 && fabsf(v - (4.0f + 8.0f * (j + 1))) < 6.0f) counts[j + 1]++;
    }
    size_t offsets[33];
    offsets[0] = 0;
    for (int j = 0; j < 32; j++) offsets[j + 1] = offsets[j] + counts[j];
    float *buf = malloc(sizeof(float) * (offsets[32] ? offsets[32] : 1));
    if (!buf) return;
    size_t pos[32];
    memcpy(pos, offsets, sizeof(pos));
    for (size_t i = 0; i < n; i++) {
        float v = a[i], bv = b[i];
        int j = (int)floorf((v - 4.0f) * 0.125f);
        if (j >= 0 && j < 32 && fabsf(v - (4.0f + 8.0f * j)) < 6.0f) buf[pos[j]++] = bv;
        if (j + 1 >= 0 && j + 1 < 32 && fabsf(v - (4.0f + 8.0f * (j + 1))) < 6.0f) buf[pos[j + 1]++] = bv;
    }
    for (int j = 0; j < 32; j++) {
        if (counts[j] > (size_t)min_count)
            out[j] = (double)median_f32(buf + offsets[j], counts[j]);
        else
            out[j] = NAN;
    }
    free(buf);
}

/* Single-pass binned median and IQR for retype.true_tone. Writes target and known (uint8 bool). */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
void true_tone_apply(const float *restrict wide, const float *restrict printed, const uint8_t *restrict calm,
                     size_t n, int step, int least, int darkest, float *restrict target, uint8_t *restrict known)
{
    int k0 = darkest / step, k1 = 240 / step;
    int nb = k1 - k0 + 1;
    if (nb <= 0 || nb > 256) return;
    size_t counts[256] = {0};
    float inv = 1.0f / (float)step;
    for (size_t i = 0; i < n; i++) {
        if (!calm[i]) continue;
        int k = (int)(wide[i] * inv);
        if (k >= k0 && k <= k1) counts[k - k0]++;
    }
    size_t offsets[257];
    offsets[0] = 0;
    for (int j = 0; j < nb; j++) offsets[j + 1] = offsets[j] + counts[j];
    float *buf = malloc(sizeof(float) * (offsets[nb] ? offsets[nb] : 1));
    if (!buf) return;
    size_t pos[256];
    memcpy(pos, offsets, sizeof(size_t) * (size_t)nb);
    for (size_t i = 0; i < n; i++) {
        if (!calm[i]) continue;
        int k = (int)(wide[i] * inv);
        if (k >= k0 && k <= k1) buf[pos[k - k0]++] = printed[i] - wide[i];
    }
    float shift[256];
    uint8_t ok[256];
    for (int j = 0; j < nb; j++) {
        if (counts[j] < (size_t)least) {
            shift[j] = 0.0f; ok[j] = 0;
            continue;
        }
        float *arr = buf + offsets[j];
        double q75 = percentile_f(arr, counts[j], 0.75);
        double q25 = percentile_f(arr, counts[j], 0.25);
        if (q75 - q25 > 9.0) {
            shift[j] = 0.0f; ok[j] = 0;
        } else {
            shift[j] = median_f32(arr, counts[j]);
            ok[j] = 1;
        }
    }
    free(buf);
    for (size_t i = 0; i < n; i++) {
        float w = wide[i];
        int k = (int)(w * inv);
        if (k >= k0 && k <= k1 && ok[k - k0]) {
            target[i] = w + shift[k - k0];
            known[i] = 1;
        } else {
            target[i] = w;
            known[i] = 0;
        }
    }
}

/* Linear interpolation into a 256-entry table indexed by 0..255, matching np.interp(x, np.arange(256), fp) bit for bit. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
void interp_256(const float *restrict x, size_t n, const double *restrict fp, double *restrict out)
{
    for (size_t i = 0; i < n; i++) {
        double v = (double)x[i];
        if (v <= 0.0) {
            out[i] = fp[0];
        } else if (v >= 255.0) {
            out[i] = fp[255];
        } else {
            int k = (int)v;
            double slope = fp[k + 1] - fp[k];
            out[i] = slope * (v - (double)k) + fp[k];
        }
    }
}

/* Per-label maximum of a uint8 image, replacing np.maximum.at(peak, labels.ravel(), image.ravel()). */
void label_max_u8(const int32_t *restrict labels, const uint8_t *restrict image, size_t n, float *restrict peak)
{
    for (size_t i = 0; i < n; i++) {
        int32_t k = labels[i];
        float v = (float)image[i];
        if (v > peak[k]) peak[k] = v;
    }
}

/* Composite uint8 glyphs into a tight (tile_h x tile_w) tile.
   mode 0: max compositing (_layout_runs); mode 1: Pillow MULDIV255 alpha-over (plain shaped). */
void compose_tile(const uint8_t *const *ptrs, const int *ws, const int *hs, const int *xs, const int *ys,
                  int count, int tile_w, int tile_h, int mode, uint8_t *restrict out)
{
    memset(out, 0, (size_t)tile_w * tile_h);
    for (int k = 0; k < count; k++) {
        const uint8_t *src = ptrs[k];
        int gw = ws[k], gh = hs[k], ox = xs[k], oy = ys[k];
        int r0 = oy < 0 ? -oy : 0, r1 = oy + gh > tile_h ? tile_h - oy : gh;
        int c0 = ox < 0 ? -ox : 0, c1 = ox + gw > tile_w ? tile_w - ox : gw;
        if (r0 >= r1 || c0 >= c1) continue;
        if (mode == 0) {
            for (int r = r0; r < r1; r++) {
                const uint8_t *s = src + (size_t)r * gw;
                uint8_t *d = out + (size_t)(oy + r) * tile_w + ox;
                for (int c = c0; c < c1; c++)
                    if (s[c] > d[c]) d[c] = s[c];
            }
        } else {
            for (int r = r0; r < r1; r++) {
                const uint8_t *s = src + (size_t)r * gw;
                uint8_t *d = out + (size_t)(oy + r) * tile_w + ox;
                for (int c = c0; c < c1; c++) {
                    int a = s[c];
                    if (!a) continue;
                    int dv = d[c];
                    if (!dv) { d[c] = (uint8_t)a; continue; }
                    int t = dv * a + 128;
                    d[c] = (uint8_t)(dv + a - ((t + (t >> 8)) >> 8));
                }
            }
        }
    }
}

/* Exact NumPy float32 pairwise summation of a[i] * b[i] (block size 128, 8 accumulators). */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static float pw_dot_f32(const float *restrict a, const float *restrict b, size_t n)
{
    if (n < 8) {
        float r = 0.0f;
        for (size_t i = 0; i < n; i++) r += a[i] * b[i];
        return r;
    } else if (n <= 128) {
        float r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k] * b[k];
        size_t i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k] * b[i + k];
        }
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i] * b[i];
        return res;
    } else {
        size_t n2 = n / 2;
        n2 -= n2 % 8;
        return pw_dot_f32(a, b, n2) + pw_dot_f32(a + n2, b + n2, n - n2);
    }
}

/* Exact vector_type.cosine(a, b) for float32 arrays, matching NumPy pairwise sum and float32 division bit for bit. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
double cosine_f32(const float *restrict a, const float *restrict b, size_t n)
{
    float sab = pw_dot_f32(a, b, n);
    float saa = pw_dot_f32(a, a, n);
    float sbb = pw_dot_f32(b, b, n);
    float den_f = sqrtf(saa * sbb);
    double den_d = (double)den_f;
    if (den_d <= 1.0) return (double)(sab / 1.0f);
    return (double)(sab / den_f);
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
double cosine_f32_norm(const float *restrict a, const float *restrict b, size_t n, float sbb)
{
    float sab = pw_dot_f32(a, b, n);
    float saa = pw_dot_f32(a, a, n);
    float den_f = sqrtf(saa * sbb);
    double den_d = (double)den_f;
    if (den_d <= 1.0) return (double)(sab / 1.0f);
    return (double)(sab / den_f);
}

/* Exact NumPy float32 pairwise dot product when array A is zero outside [by0..by1, bx0..bx1] in an (H x W) image.
   Preserves the exact pairwise summation tree and 8-accumulator slots bit for bit for non-negative finite floats. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static void pw_sub_pair_f32(const float *restrict sub, int sw,
                            const float *restrict b, int W,
                            int by0, int by1, int bx0, int bx1,
                            size_t off, size_t n, float *out_ab, float *out_aa)
{
    size_t lo_px = (size_t)by0 * W + (size_t)bx0;
    size_t hi_px = (size_t)(by1 - 1) * W + (size_t)bx1;
    if (off >= hi_px || off + n <= lo_px) {
        *out_ab = 0.0f;
        *out_aa = 0.0f;
        return;
    }
    if (n < 8) {
        float rab = 0.0f, raa = 0.0f;
        int y = (int)(off / (size_t)W), x = (int)(off - (size_t)y * W);
        for (size_t i = 0; i < n; i++) {
            if (y >= by0 && y < by1 && x >= bx0 && x < bx1) {
                float av = sub[(size_t)(y - by0) * sw + (x - bx0)];
                rab += av * b[off + i];
                raa += av * av;
            }
            if (++x == W) { x = 0; y++; }
        }
        *out_ab = rab; *out_aa = raa;
        return;
    } else if (n <= 128) {
        float rab[8] = {0}, raa[8] = {0};
        size_t i = 0;
        int y = (int)(off / (size_t)W), x = (int)(off - (size_t)y * W);
        for (; i + 8 <= n; i += 8) {
            if (y >= by0 && y < by1 && x >= bx0 && x + 8 <= bx1) {
                const float *sr = sub + (size_t)(y - by0) * sw + (x - bx0);
                const float *br = b + off + i;
                for (int k = 0; k < 8; k++) {
                    float av = sr[k];
                    rab[k] += av * br[k];
                    raa[k] += av * av;
                }
                x += 8;
                if (x >= W) { x -= W; y++; }
            } else if (x + 8 <= W && (y < by0 || y >= by1 || x + 8 <= bx0 || x >= bx1)) {
                x += 8;
                if (x == W) { x = 0; y++; }
            } else {
                for (int k = 0; k < 8; k++) {
                    if (y >= by0 && y < by1 && x >= bx0 && x < bx1) {
                        float av = sub[(size_t)(y - by0) * sw + (x - bx0)];
                        rab[k] += av * b[off + i + k];
                        raa[k] += av * av;
                    }
                    if (++x == W) { x = 0; y++; }
                }
            }
        }
        float res_ab = ((rab[0] + rab[1]) + (rab[2] + rab[3])) + ((rab[4] + rab[5]) + (rab[6] + rab[7]));
        float res_aa = ((raa[0] + raa[1]) + (raa[2] + raa[3])) + ((raa[4] + raa[5]) + (raa[6] + raa[7]));
        for (; i < n; i++) {
            if (y >= by0 && y < by1 && x >= bx0 && x < bx1) {
                float av = sub[(size_t)(y - by0) * sw + (x - bx0)];
                res_ab += av * b[off + i];
                res_aa += av * av;
            }
            if (++x == W) { x = 0; y++; }
        }
        *out_ab = res_ab; *out_aa = res_aa;
        return;
    } else {
        size_t n2 = n / 2;
        n2 -= n2 % 8;
        float ab1, aa1, ab2, aa2;
        pw_sub_pair_f32(sub, sw, b, W, by0, by1, bx0, bx1, off, n2, &ab1, &aa1);
        pw_sub_pair_f32(sub, sw, b, W, by0, by1, bx0, bx1, off + n2, n - n2, &ab2, &aa2);
        *out_ab = ab1 + ab2;
        *out_aa = aa1 + aa2;
    }
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
double cosine_sub_f32_norm(const float *restrict sub, int sw,
                           const float *restrict b, int H, int W,
                           int by0, int by1, int bx0, int bx1, float sbb)
{
    if (by0 >= by1 || bx0 >= bx1) return 0.0;
    float sab = 0.0f, saa = 0.0f;
    pw_sub_pair_f32(sub, sw, b, W, by0, by1, bx0, bx1, 0, (size_t)H * W, &sab, &saa);
    float den_f = sqrtf(saa * sbb);
    double den_d = (double)den_f;
    if (den_d <= 1.0) return (double)(sab / 1.0f);
    return (double)(sab / den_f);
}

static float *tls_buf(size_t need);
static uint8_t *tls_u8(size_t need);

/* Pack a[mask] and b[mask] over a 2D (h x w) window with row strides astr, bstr, then compute exact cosine_f32. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
double cosine_masked_f32(const float *restrict a, int astr, const float *restrict b, int bstr,
                         const uint8_t *restrict mask, int h, int w)
{
    size_t max_n = (size_t)h * w;
    float *buf = tls_buf(2 * max_n);
    if (!buf) return 0.0;
    float *pa = buf, *pb = buf + max_n;
    size_t n = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t *mr = mask + (size_t)y * w;
        const float *ar = a + (size_t)y * astr;
        const float *br = b + (size_t)y * bstr;
        for (int x = 0; x < w; x++) {
            if (mr[x]) {
                pa[n] = ar[x];
                pb[n] = br[x];
                n++;
            }
        }
    }
    return cosine_f32(pa, pb, n);
}

/* Find tight bbox of (cover > 0.3f) padded by 4 px -> [dy0..dy1, dx0..dx1] and write exact 9x9 dilated uint8 mask.
   Returns 1 if any pixel > 0.3f exists, 0 otherwise. */
int dilate9_bbox_f32(const float *restrict cover, int h, int w, int *bbox_out, uint8_t *restrict mask_out)
{
    int y0 = h, y1 = -1, x0 = w, x1 = -1;
    for (int y = 0; y < h; y++) {
        const float *row = cover + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            if (row[x] > 0.3f) {
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
            }
        }
    }
    if (y1 < y0) return 0;
    int dy0 = y0 - 4; if (dy0 < 0) dy0 = 0;
    int dy1 = y1 + 5; if (dy1 > h) dy1 = h;
    int dx0 = x0 - 4; if (dx0 < 0) dx0 = 0;
    int dx1 = x1 + 5; if (dx1 > w) dx1 = w;
    bbox_out[0] = dy0; bbox_out[1] = dy1; bbox_out[2] = dx0; bbox_out[3] = dx1;
    int dh = dy1 - dy0, dw = dx1 - dx0;
    uint8_t *near_h = tls_u8((size_t)dh * dw);
    if (!near_h) return 0;
    for (int r = 0; r < dh; r++) {
        const float *crow = cover + (size_t)(dy0 + r) * w;
        uint8_t *nh = near_h + (size_t)r * dw;
        int cnt = 0;
        int init_l = dx0 - 4; if (init_l < 0) init_l = 0;
        int init_r = dx0 + 4; if (init_r >= w) init_r = w - 1;
        for (int gx = init_l; gx <= init_r; gx++) cnt += (crow[gx] > 0.3f);
        nh[0] = (uint8_t)(cnt > 0);
        for (int j = 1; j < dw; j++) {
            int gx_out = dx0 + j - 5;
            int gx_in = dx0 + j + 4;
            if (gx_out >= 0) cnt -= (crow[gx_out] > 0.3f);
            if (gx_in < w) cnt += (crow[gx_in] > 0.3f);
            nh[j] = (uint8_t)(cnt > 0);
        }
    }
    for (int j = 0; j < dw; j++) {
        int cnt = 0;
        for (int r = 0; r < 5 && r < dh; r++) cnt += near_h[(size_t)r * dw + j];
        mask_out[j] = (uint8_t)(cnt > 0);
        for (int r = 1; r < dh; r++) {
            if (r - 5 >= 0) cnt -= near_h[(size_t)(r - 5) * dw + j];
            if (r + 4 < dh) cnt += near_h[(size_t)(r + 4) * dw + j];
            mask_out[(size_t)r * dw + j] = (uint8_t)(cnt > 0);
        }
    }
    return 1;
}

static float *tls_buf(size_t need)
{
    static __thread float *buf = NULL;
    static __thread size_t cap = 0;
    if (need > cap) {
        free(buf);
        buf = malloc(sizeof(float) * need);
        cap = buf ? need : 0;
    }
    return buf;
}

static void gauss_kernel(double sigma, float *k, int *reach_out)
{
    if (sigma < 0.3) sigma = 0.3;
    int n = (int)lrint(sigma * 8 + 1) | 1, reach = n / 2;
    if (reach > 63) reach = 63;
    double sum = 0;
    for (int i = 0; i <= reach; i++) sum += (i ? 2 : 1) * exp(-i * i / (2 * sigma * sigma));
    for (int i = 0; i <= reach; i++) k[i] = (float)(exp(-i * i / (2 * sigma * sigma)) / sum);
    *reach_out = reach;
}

/* Separable Gaussian blur with precomputed kernel k[0..reach], BORDER_REFLECT_101.
   room holds w * h + w + 2 * reach floats. */
static void blur_with_kernel(const float *restrict in, float *restrict out, int w, int h,
                             const float *restrict k, int reach, float *restrict room)
{
    float *line = room + (size_t)w * h;
    for (int y = 0; y < h; y++) {
        const float *row = in + (size_t)y * w;
        float *to = room + (size_t)y * w;
        for (int x = -reach; x < w + reach; x++) line[x + reach] = row[mirrored(x, w)];
        const float *mid = line + reach;
        float k0 = k[0];
        for (int x = 0; x < w; x++) to[x] = mid[x] * k0;
        for (int i = 1; i <= reach; i++) {
            const float *a = mid - i, *b = mid + i;
            float f = k[i];
            for (int x = 0; x < w; x++) to[x] += (a[x] + b[x]) * f;
        }
    }
    for (int y = 0; y < h; y++) {
        float *to = out + (size_t)y * w;
        const float *mid = room + (size_t)y * w;
        float k0 = k[0];
        for (int x = 0; x < w; x++) to[x] = mid[x] * k0;
        for (int i = 1; i <= reach; i++) {
            const float *a = room + (size_t)mirrored(y - i, h) * w;
            const float *b = room + (size_t)mirrored(y + i, h) * w;
            float f = k[i];
            for (int x = 0; x < w; x++) to[x] += (a[x] + b[x]) * f;
        }
    }
}

/* Exact 4x4 INTER_AREA uint8 downsampling, matching cv2.resize(..., INTER_AREA). */
void shrink4_u8(const uint8_t *restrict in, int in_stride, uint8_t *restrict out, int out_stride, int w, int h)
{
    for (int y = 0; y < h; y++) {
        const uint8_t *r0 = in + (size_t)(4 * y) * in_stride;
        const uint8_t *r1 = r0 + in_stride;
        const uint8_t *r2 = r1 + in_stride;
        const uint8_t *r3 = r2 + in_stride;
        uint8_t *dst = out + (size_t)y * out_stride;
        for (int x = 0; x < w; x++) {
            int c = 4 * x;
            int sum = (int)r0[c] + r0[c + 1] + r0[c + 2] + r0[c + 3]
                    + (int)r1[c] + r1[c + 1] + r1[c + 2] + r1[c + 3]
                    + (int)r2[c] + r2[c + 1] + r2[c + 2] + r2[c + 3]
                    + (int)r3[c] + r3[c + 1] + r3[c + 2] + r3[c + 3];
            dst[x] = (uint8_t)((sum + 7 + ((sum >> 4) & 1)) >> 4);
        }
    }
}

static uint8_t *tls_u8(size_t need)
{
    static __thread uint8_t *buf = NULL;
    static __thread size_t cap = 0;
    if (need > cap) {
        free(buf);
        buf = malloc(need);
        cap = buf ? need : 0;
    }
    return buf;
}

typedef struct {
    int sx0, sx1, sx2;
    float a0, am, a2;
} AreaSpan;

static AreaSpan *tls_span(size_t need)
{
    static __thread AreaSpan *buf = NULL;
    static __thread size_t cap = 0;
    if (need > cap) {
        free(buf);
        buf = malloc(sizeof(AreaSpan) * need);
        cap = buf ? need : 0;
    }
    return buf;
}

/* OpenCV computeResizeAreaTab + separable INTER_AREA uint8 downsampling (sw >= dw && sh >= dh). */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static int resize_area_u8(const uint8_t *restrict src, int sh, int sw,
                          uint8_t *restrict dst, int dh, int dw)
{
    if (sw < dw || sh < dh || dw <= 0 || dh <= 0) return 0;
    if (sw % dw == 0 && sh % dh == 0) {
        int isx = sw / dw, isy = sh / dh;
        float inv = 1.0f / (float)(isx * isy);
        for (int dy = 0; dy < dh; dy++) {
            uint8_t *restrict drow = dst + (size_t)dy * dw;
            int sy0 = dy * isy;
            for (int dx = 0; dx < dw; dx++) {
                int sx0 = dx * isx, sum = 0;
                for (int r = 0; r < isy; r++) {
                    const uint8_t *restrict srow = src + (size_t)(sy0 + r) * sw + sx0;
                    for (int c = 0; c < isx; c++) sum += srow[c];
                }
                long v = lrintf((float)sum * inv);
                drow[dx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
            }
        }
        return 1;
    }
    double scale_x = (double)sw / (double)dw;
    double scale_y = (double)sh / (double)dh;
    AreaSpan *spans = tls_span((size_t)dw + (size_t)dh);
    /* Streaming L1-resident horizontal buffer: only 3 rows of dw floats (acc, hrow, prev_hrow). */
    float *buf = tls_buf((size_t)dw * 3);
    if (!spans || !buf) return 0;
    AreaSpan *xspan = spans, *yspan = spans + dw;

    for (int dx = 0; dx < dw; dx++) {
        double fsx1 = dx * scale_x, fsx2 = fsx1 + scale_x;
        double cell = scale_x < (sw - fsx1) ? scale_x : (sw - fsx1);
        int sx1 = (int)ceil(fsx1), sx2 = (int)floor(fsx2);
        if (sx2 > sw - 1) sx2 = sw - 1;
        if (sx1 > sx2) sx1 = sx2;
        float a0 = (sx1 - fsx1 > 1e-3) ? (float)((sx1 - fsx1) / cell) : 0.0f;
        float am = (float)(1.0 / cell);
        float a2 = 0.0f;
        if (fsx2 - sx2 > 1e-3) {
            double rem = fsx2 - sx2;
            if (rem > 1.0) rem = 1.0;
            if (rem > cell) rem = cell;
            a2 = (float)(rem / cell);
        }
        xspan[dx] = (AreaSpan){sx1 - 1, sx1, sx2, a0, am, a2};
    }
    for (int dy = 0; dy < dh; dy++) {
        double fsy1 = dy * scale_y, fsy2 = fsy1 + scale_y;
        double cell = scale_y < (sh - fsy1) ? scale_y : (sh - fsy1);
        int sy1 = (int)ceil(fsy1), sy2 = (int)floor(fsy2);
        if (sy2 > sh - 1) sy2 = sh - 1;
        if (sy1 > sy2) sy1 = sy2;
        float a0 = (sy1 - fsy1 > 1e-3) ? (float)((sy1 - fsy1) / cell) : 0.0f;
        float am = (float)(1.0 / cell);
        float a2 = 0.0f;
        if (fsy2 - sy2 > 1e-3) {
            double rem = fsy2 - sy2;
            if (rem > 1.0) rem = 1.0;
            if (rem > cell) rem = cell;
            a2 = (float)(rem / cell);
        }
        yspan[dy] = (AreaSpan){sy1 - 1, sy1, sy2, a0, am, a2};
    }

    float *restrict acc = buf;
    float *restrict hrow = buf + (size_t)dw;
    float *restrict cached_row = buf + (size_t)dw * 2;
    int cached_sy = -1;

    for (int dy = 0; dy < dh; dy++) {
        const AreaSpan ysp = yspan[dy];
        if (ysp.a0) {
            int sy = ysp.sx0;
            const float *restrict brow;
            if (sy >= 0 && sy == cached_sy) {
                brow = cached_row;
            } else {
                const uint8_t *restrict srow = src + (size_t)sy * sw;
                for (int dx = 0; dx < dw; dx++) {
                    const AreaSpan sp = xspan[dx];
                    float v = sp.a0 ? (float)srow[sp.sx0] * sp.a0 : 0.0f;
                    for (int sx = sp.sx1; sx < sp.sx2; sx++) v += (float)srow[sx] * sp.am;
                    if (sp.a2) v += (float)srow[sp.sx2] * sp.a2;
                    hrow[dx] = v;
                }
                brow = hrow;
            }
            float a = ysp.a0;
            for (int dx = 0; dx < dw; dx++) acc[dx] = brow[dx] * a;
        } else {
            memset(acc, 0, sizeof(float) * (size_t)dw);
        }
        float am = ysp.am;
        for (int sy = ysp.sx1; sy < ysp.sx2; sy++) {
            const uint8_t *restrict srow = src + (size_t)sy * sw;
            for (int dx = 0; dx < dw; dx++) {
                const AreaSpan sp = xspan[dx];
                float v = sp.a0 ? (float)srow[sp.sx0] * sp.a0 : 0.0f;
                for (int sx = sp.sx1; sx < sp.sx2; sx++) v += (float)srow[sx] * sp.am;
                if (sp.a2) v += (float)srow[sp.sx2] * sp.a2;
                acc[dx] += v * am;
            }
        }
        if (ysp.a2) {
            int sy = ysp.sx2;
            const uint8_t *restrict srow = src + (size_t)sy * sw;
            float a = ysp.a2;
            for (int dx = 0; dx < dw; dx++) {
                const AreaSpan sp = xspan[dx];
                float v = sp.a0 ? (float)srow[sp.sx0] * sp.a0 : 0.0f;
                for (int sx = sp.sx1; sx < sp.sx2; sx++) v += (float)srow[sx] * sp.am;
                if (sp.a2) v += (float)srow[sp.sx2] * sp.a2;
                cached_row[dx] = v;
                acc[dx] += v * a;
            }
            cached_sy = sy;
        }
        uint8_t *restrict drow = dst + (size_t)dy * dw;
        for (int dx = 0; dx < dw; dx++) {
            long v = lrintf(acc[dx]);
            drow[dx] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
    }
    return 1;
}

/* Exposed for unit testing against cv2.resize(..., INTER_AREA). */
int resize_area_u8_pub(const uint8_t *restrict src, int sh, int sw,
                       uint8_t *restrict dst, int dh, int dw)
{
    return resize_area_u8(src, sh, sw, dst, dh, dw);
}

/* Exact OpenCV uint8 GaussianBlur((5,5), 0.7) -> float32 -> exact NumPy cosine_f32_norm. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double blur5_07_cosine(const uint8_t *restrict stamp, int h, int w,
                              const float *restrict ref, float ref_norm)
{
    size_t sz = (size_t)h * w;
    /* Horizontal pass into int32, vertical blurred float32 into bf32 (both in tls_buf). */
    float *fbuf = tls_buf(2 * sz + (size_t)w + 8);
    if (!fbuf) return 0.0;
    int *tmp = (int *)fbuf;
    float *bf32 = fbuf + sz;
    int *row_pad = (int *)(bf32 + sz);
    for (int y = 0; y < h; y++) {
        const uint8_t *s = stamp + (size_t)y * w;
        for (int x = -2; x < w + 2; x++) row_pad[x + 2] = (int)s[mirrored(x, w)];
        const int *m = row_pad + 2;
        int *d = tmp + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            d[x] = 2 * (m[x - 2] + m[x + 2]) + 53 * (m[x - 1] + m[x + 1]) + 146 * m[x];
        }
    }
    for (int y = 0; y < h; y++) {
        const int *r0 = tmp + (size_t)mirrored(y - 2, h) * w;
        const int *r1 = tmp + (size_t)mirrored(y - 1, h) * w;
        const int *r2 = tmp + (size_t)y * w;
        const int *r3 = tmp + (size_t)mirrored(y + 1, h) * w;
        const int *r4 = tmp + (size_t)mirrored(y + 2, h) * w;
        float *dst = bf32 + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            int v = (2 * (r0[x] + r4[x]) + 53 * (r1[x] + r3[x]) + 146 * r2[x] + 32768) >> 16;
            if (v < 0) v = 0; else if (v > 255) v = 255;
            dst[x] = (float)v;
        }
    }
    return cosine_f32_norm(bf32, ref, sz, ref_norm);
}

/* Fused ASCII layout + aspect check + compose + INTER_AREA resize into dst_stamp (dst_h x dst_w).
   Returns: 1 on success, 0 if empty/aspect-skip, -1 if upsampling fallback needed. */
int layout_resize_ascii(const uint64_t *ptrs, const int *ws, const int *hs,
                        const int *xs, const int *ys,
                        const int *gxs, const int *gys, const int *gws, const int *ghs,
                        const double *advs, const uint8_t *text, int n,
                        int bw, int bh, double lo, double hi,
                        int dst_w, int dst_h, uint8_t *restrict dst_stamp)
{
    double pen = 0.0;
    int tx0 = 1 << 30, ty0 = 1 << 30, tx1 = -(1 << 30), ty1 = -(1 << 30);
    int px_arr[256];
    int count = 0;
    if (n > 256) return -1;
    for (int i = 0; i < n; i++) {
        uint8_t c = text[i];
        if (c >= 128) return -1;
        if (c != ' ') {
            int gw = gws[c], gh = ghs[c];
            if (gw && gh) {
                int px = (int)lrint(pen + (double)xs[c]);
                int y = ys[c];
                if (px + gxs[c] < tx0) tx0 = px + gxs[c];
                if (y + gys[c] < ty0) ty0 = y + gys[c];
                if (px + gxs[c] + gw > tx1) tx1 = px + gxs[c] + gw;
                if (y + gys[c] + gh > ty1) ty1 = y + gys[c] + gh;
                px_arr[i] = px;
                count++;
            } else {
                px_arr[i] = 1 << 30;
            }
        } else {
            px_arr[i] = 1 << 30;
        }
        pen += advs[c];
    }
    if (!count || tx1 <= tx0 || ty1 <= ty0) return 0;
    int tw = tx1 - tx0, th = ty1 - ty0;
    double ratio = (double)bw * (double)th / ((double)bh * (double)tw);
    if (!(lo < ratio && ratio < hi)) return 0;
    if (tw < dst_w || th < dst_h) return -1;

    size_t tile_sz = (size_t)tw * th;
    uint8_t *tile = tls_u8(tile_sz);
    if (!tile) return -1;
    memset(tile, 0, tile_sz);
    int max_x = 0;
    for (int i = 0; i < n; i++) {
        int px = px_arr[i];
        if (px == (1 << 30)) continue;
        uint8_t c = text[i];
        const uint8_t *src = (const uint8_t *)(uintptr_t)ptrs[c];
        int w = ws[c], h = hs[c];
        int ox = px - tx0, oy = ys[c] - ty0;
        int r0 = oy < 0 ? -oy : 0, r1 = oy + h > th ? th - oy : h;
        int c0 = ox < 0 ? -ox : 0, c1 = ox + w > tw ? tw - ox : w;
        int len = c1 - c0;
        if (len <= 0 || r1 <= r0) continue;
        if (ox + c0 >= max_x) {
            for (int r = r0; r < r1; r++) {
                memcpy(tile + (size_t)(oy + r) * tw + (ox + c0), src + (size_t)r * w + c0, (size_t)len);
            }
        } else {
            for (int r = r0; r < r1; r++) {
                const uint8_t *restrict sr = src + (size_t)r * w + c0;
                uint8_t *restrict dr = tile + (size_t)(oy + r) * tw + (ox + c0);
                for (int j = 0; j < len; j++) {
                    dr[j] = sr[j] > dr[j] ? sr[j] : dr[j];
                }
            }
        }
        if (ox + c1 > max_x) max_x = ox + c1;
    }
    return resize_area_u8(tile, th, tw, dst_stamp, dst_h, dst_w) ? 1 : -1;
}

/* Fused ASCII layout + aspect check + compose + INTER_AREA resize + blur + cosine.
   fixed5=1: font_search.shortlist (uint8 GaussianBlur (5,5) 0.7).
   fixed5=0: block_type.glance (float32 GaussianBlur sigma).
   Returns: -1.0 if empty/aspect-skip, -2.0 if upsampling fallback needed, else score >= 0. */
double shortlist_ascii(const uint64_t *ptrs, const int *ws, const int *hs,
                       const int *xs, const int *ys,
                       const int *gxs, const int *gys, const int *gws, const int *ghs,
                       const double *advs, const uint8_t *text, int n,
                       int bw, int bh, double lo, double hi,
                       int dst_w, int dst_h, int fixed5, double sigma,
                       const float *restrict ref, double ref_norm)
{
    double pen = 0.0;
    int tx0 = 1 << 30, ty0 = 1 << 30, tx1 = -(1 << 30), ty1 = -(1 << 30);
    int px_arr[256];
    int count = 0;
    if (n > 256) return -2.0;
    for (int i = 0; i < n; i++) {
        uint8_t c = text[i];
        if (c >= 128) return -2.0;
        if (c != ' ') {
            int gw = gws[c], gh = ghs[c];
            if (gw && gh) {
                int px = (int)lrint(pen + (double)xs[c]);
                int y = ys[c];
                if (px + gxs[c] < tx0) tx0 = px + gxs[c];
                if (y + gys[c] < ty0) ty0 = y + gys[c];
                if (px + gxs[c] + gw > tx1) tx1 = px + gxs[c] + gw;
                if (y + gys[c] + gh > ty1) ty1 = y + gys[c] + gh;
                px_arr[i] = px;
                count++;
            } else {
                px_arr[i] = 1 << 30;
            }
        } else {
            px_arr[i] = 1 << 30;
        }
        pen += advs[c];
    }
    if (!count || tx1 <= tx0 || ty1 <= ty0) return -1.0;
    int tw = tx1 - tx0, th = ty1 - ty0;
    double ratio = (double)bw * (double)th / ((double)bh * (double)tw);
    if (!(lo < ratio && ratio < hi)) return -1.0;
    if (tw < dst_w || th < dst_h) return -2.0;

    size_t tile_sz = (size_t)tw * th;
    size_t stamp_sz = (size_t)dst_w * dst_h;
    uint8_t *scratch = tls_u8(tile_sz + stamp_sz);
    if (!scratch) return -2.0;
    uint8_t *tile = scratch;
    uint8_t *stamp = scratch + tile_sz;
    memset(tile, 0, tile_sz);
    int max_x = 0;
    for (int i = 0; i < n; i++) {
        int px = px_arr[i];
        if (px == (1 << 30)) continue;
        uint8_t c = text[i];
        const uint8_t *src = (const uint8_t *)(uintptr_t)ptrs[c];
        int w = ws[c], h = hs[c];
        int ox = px - tx0, oy = ys[c] - ty0;
        int r0 = oy < 0 ? -oy : 0, r1 = oy + h > th ? th - oy : h;
        int c0 = ox < 0 ? -ox : 0, c1 = ox + w > tw ? tw - ox : w;
        int len = c1 - c0;
        if (len <= 0 || r1 <= r0) continue;
        if (ox + c0 >= max_x) {
            for (int r = r0; r < r1; r++) {
                memcpy(tile + (size_t)(oy + r) * tw + (ox + c0), src + (size_t)r * w + c0, (size_t)len);
            }
        } else {
            for (int r = r0; r < r1; r++) {
                const uint8_t *restrict sr = src + (size_t)r * w + c0;
                uint8_t *restrict dr = tile + (size_t)(oy + r) * tw + (ox + c0);
                for (int j = 0; j < len; j++) {
                    dr[j] = sr[j] > dr[j] ? sr[j] : dr[j];
                }
            }
        }
        if (ox + c1 > max_x) max_x = ox + c1;
    }
    if (!resize_area_u8(tile, th, tw, stamp, dst_h, dst_w)) return -2.0;
    if (fixed5) {
        return blur5_07_cosine(stamp, dst_h, dst_w, ref, (float)ref_norm);
    }
    return -2.0;
}

/* Sparse multi-kernel max filter2D on uint8 (BORDER_REFLECT_101), matching cv2.max + cv2.filter2D.
   All kernels are convex combinations inside [-5..+5]^2, so any pixel whose 11x11 box max
   is <= min_out is guaranteed to output <= min_out and is skipped immediately. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
void thin_along_u8(const uint8_t *restrict src, int h, int w,
                   const int *restrict dy_arr, const int *restrict dx_arr,
                   const float *restrict wt_arr, const int *restrict k_starts, int n_kernels,
                   int min_out, uint8_t *restrict out)
{
    int pad = 5;
    int pw = w + 2 * pad, ph = h + 2 * pad;
    size_t bsz = (size_t)ph * pw;
    size_t hsz = (size_t)ph * w;
    uint8_t *scratch = tls_u8(bsz + hsz + (size_t)w);
    if (!scratch) return;
    uint8_t *buf = scratch;
    uint8_t *hmax = scratch + bsz;
    uint8_t *vmax = hmax + hsz;
    /* Pre-pad once with BORDER_REFLECT_101 so the inner loop has zero bounds checks. */
    for (int y = -pad; y < h + pad; y++) {
        const uint8_t *srow = src + (size_t)mirrored(y, h) * w;
        uint8_t *drow = buf + (size_t)(y + pad) * pw;
        for (int x = -pad; x < 0; x++) drow[x + pad] = srow[mirrored(x, w)];
        memcpy(drow + pad, srow, (size_t)w);
        for (int x = w; x < w + pad; x++) drow[x + pad] = srow[mirrored(x, w)];
        /* Horizontal 11-wide max on this padded row (for box-max early skip). */
        uint8_t *hrow = hmax + (size_t)(y + pad) * w;
        for (int x = 0; x < w; x++) {
            const uint8_t *p = drow + x;
            uint8_t m = p[0];
            for (int d = 1; d < 11; d++) if (p[d] > m) m = p[d];
            hrow[x] = m;
        }
    }
    int total_taps = k_starts[n_kernels];
    int offs[512];
    if (total_taps > 512) return;
    for (int t = 0; t < total_taps; t++) offs[t] = dy_arr[t] * pw + dx_arr[t];

    for (int y = 0; y < h; y++) {
        /* Vertical 11-tall max of hmax rows [y..y+10]. */
        memcpy(vmax, hmax + (size_t)y * w, (size_t)w);
        for (int d = 1; d < 11; d++) {
            const uint8_t *restrict hr = hmax + (size_t)(y + d) * w;
            for (int x = 0; x < w; x++) {
                if (hr[x] > vmax[x]) vmax[x] = hr[x];
            }
        }
        const uint8_t *prow = buf + (size_t)(y + pad) * pw + pad;
        uint8_t *orow = out + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            if ((int)vmax[x] <= min_out) {
                orow[x] = 0;
                continue;
            }
            const uint8_t *c = prow + x;
            int best = 0;
            for (int k = 0; k < n_kernels; k++) {
                float acc = 0.0f;
                int s0 = k_starts[k], s1 = k_starts[k + 1];
                for (int t = s0; t < s1; t++) {
                    acc += (float)c[offs[t]] * wt_arr[t];
                }
                int v = (int)lrintf(acc);
                if (v > best) best = v;
            }
            orow[x] = (uint8_t)(best > 255 ? 255 : best);
        }
    }
}

/* Exact masked dilation of a float32 image by an ellipse defined by chord half-widths reach[0..2*r].
   Uses a rolling 1D sparse table per row so each (y, x, dy) span max is O(1) (two loads + max).
   Writes exact cv2.dilate result wherever mask[y, x] != 0, and 0.0f elsewhere. */
void dilate_ellipse_f32_masked(const float *restrict src, const uint8_t *restrict mask,
                               int h, int w, const int *restrict reach, int radius,
                               float *restrict out)
{
    memset(out, 0, sizeof(float) * (size_t)h * w);
    if (radius <= 63 && w >= 1) {
        enum { RING = 128, LEVELS = 7 };
        size_t row_floats = (size_t)LEVELS * w;
        float *ring = malloc(sizeof(float) * (size_t)RING * row_floats);
        if (ring) {
            int built = -1;
            for (int y = 0; y < h; y++) {
                const uint8_t *restrict mrow = mask + (size_t)y * w;
                float *restrict orow = out + (size_t)y * w;
                int any = 0;
                for (int x = 0; x < w; x++) { if (mrow[x]) { any = 1; break; } }
                if (!any) continue;
                int need_lo = y - radius; if (need_lo < 0) need_lo = 0;
                int need_hi = y + radius; if (need_hi >= h) need_hi = h - 1;
                if (built < need_lo - 1) built = need_lo - 1;
                while (built < need_hi) {
                    built++;
                    float *base = ring + (size_t)(built & (RING - 1)) * row_floats;
                    memcpy(base, src + (size_t)built * w, sizeof(float) * (size_t)w);
                    for (int lv = 1; lv < LEVELS; lv++) {
                        int half = 1 << (lv - 1);
                        if (half >= w) break;
                        const float *prev = base + (size_t)(lv - 1) * w;
                        float *cur = base + (size_t)lv * w;
                        int lim = w - half;
                        for (int x = 0; x < lim; x++) {
                            float a = prev[x], b = prev[x + half];
                            cur[x] = a > b ? a : b;
                        }
                    }
                }
                int dy0 = need_lo - y, dy1 = need_hi - y;
                for (int x = 0; x < w; x++) {
                    if (!mrow[x]) continue;
                    float best = -INFINITY;
                    for (int dy = dy0; dy <= dy1; dy++) {
                        int rx = reach[dy + radius];
                        if (rx < 0) continue;
                        int x0 = x - rx; if (x0 < 0) x0 = 0;
                        int x1 = x + rx; if (x1 >= w) x1 = w - 1;
                        int len = x1 - x0 + 1;
                        int lv = 31 - __builtin_clz((unsigned)len);
                        const float *tab = ring + (size_t)((y + dy) & (RING - 1)) * row_floats + (size_t)lv * w;
                        float a = tab[x0], b = tab[x1 - (1 << lv) + 1];
                        float rmax = a > b ? a : b;
                        if (rmax > best) best = rmax;
                    }
                    orow[x] = best;
                }
            }
            free(ring);
            return;
        }
    }
    for (int y = 0; y < h; y++) {
        const uint8_t *mrow = mask + (size_t)y * w;
        float *orow = out + (size_t)y * w;
        int any = 0;
        for (int x = 0; x < w; x++) { if (mrow[x]) { any = 1; break; } }
        if (!any) continue;
        int dy0 = y - radius < 0 ? -y : -radius;
        int dy1 = y + radius >= h ? (h - 1 - y) : radius;
        for (int x = 0; x < w; x++) {
            if (!mrow[x]) continue;
            float best = -INFINITY;
            for (int dy = dy0; dy <= dy1; dy++) {
                int rx = reach[dy + radius];
                if (rx < 0) continue;
                int x0 = x - rx; if (x0 < 0) x0 = 0;
                int x1 = x + rx; if (x1 >= w) x1 = w - 1;
                const float *srow = src + (size_t)(y + dy) * w;
                float rmax = srow[x0];
                for (int xx = x0 + 1; xx <= x1; xx++) {
                    if (srow[xx] > rmax) rmax = srow[xx];
                }
                if (rmax > best) best = rmax;
            }
            orow[x] = best;
        }
    }
}

/* Fused vector_type.render(): INTER_AREA resize of every glyph + max composite onto 4x canvas + 4x4 shrink.
   Returns 1 on success, 0 if any glyph needs upsampling (Python fallback). */
int render_glyphs_u8(const uint64_t *ptrs, const int *sws, const int *shs,
                     const int *ixs, const int *iys, const int *iws, const int *ihs, int n,
                     int x0, int y0, int cw, int ch, uint8_t *restrict out, int out_stride)
{
    size_t max_patch = 0;
    for (int k = 0; k < n; k++) {
        if (sws[k] < iws[k] || shs[k] < ihs[k] || iws[k] <= 0 || ihs[k] <= 0)
            return 0;
        size_t psz = (size_t)iws[k] * ihs[k];
        if (psz > max_patch) max_patch = psz;
    }
    size_t csz = (size_t)cw * ch;
    uint8_t *scratch = tls_u8(csz + max_patch);
    if (!scratch) return 0;
    uint8_t *canvas = scratch;
    uint8_t *patch = scratch + csz;
    if (n == 1 && ixs[0] == x0 && iys[0] == y0 && iws[0] == cw && ihs[0] == ch) {
        if (!resize_area_u8((const uint8_t *)(uintptr_t)ptrs[0], shs[0], sws[0], canvas, ch, cw))
            return 0;
    } else {
        memset(canvas, 0, csz);
        for (int k = 0; k < n; k++) {
            int iw = iws[k], ih = ihs[k];
            int ox = ixs[k] - x0, oy = iys[k] - y0;
            if (!resize_area_u8((const uint8_t *)(uintptr_t)ptrs[k], shs[k], sws[k], patch, ih, iw))
                return 0;
            if (k == 0) {
                for (int r = 0; r < ih; r++)
                    memcpy(canvas + (size_t)(oy + r) * cw + ox, patch + (size_t)r * iw, (size_t)iw);
            } else {
                for (int r = 0; r < ih; r++) {
                    const uint8_t *restrict sr = patch + (size_t)r * iw;
                    uint8_t *restrict dr = canvas + (size_t)(oy + r) * cw + ox;
                    for (int c = 0; c < iw; c++)
                        dr[c] = sr[c] > dr[c] ? sr[c] : dr[c];
                }
            }
        }
    }
    shrink4_u8(canvas, cw, out, out_stride, cw / 4, ch / 4);
    return 1;
}

/* Exact per-label count of pixels where mask != 0 (or mask == 0 if invert != 0).
   Replaces np.bincount(labels[mask], minlength=n) without allocating the boolean-indexed copy. */
void label_counts_u8(const int32_t *restrict labels, const uint8_t *restrict mask,
                     size_t size, int n, int invert, int64_t *restrict out)
{
    memset(out, 0, sizeof(int64_t) * (size_t)n);
    if (!invert) {
        for (size_t i = 0; i < size; i++) {
            if (mask[i]) {
                int32_t l = labels[i];
                if ((uint32_t)l < (uint32_t)n) out[l]++;
            }
        }
    } else {
        for (size_t i = 0; i < size; i++) {
            if (!mask[i]) {
                int32_t l = labels[i];
                if ((uint32_t)l < (uint32_t)n) out[l]++;
            }
        }
    }
}

/* Exact O(n^3) pair search for transplant.row_line in strict IEEE-754 float64 (no-fast-math).
   Finds the first (i, j) pair with maximum inlier count matching Python's loop order and arithmetic. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
int row_line_best(const double *restrict xs, const double *restrict ys, int n,
                  double min_dx, double max_slope, double tol,
                  int *out_i, int *out_j)
{
    int best_cnt = -1, bi = -1, bj = -1;
    for (int i = 0; i < n; i++) {
        double xi = xs[i], yi = ys[i];
        for (int j = i + 1; j < n; j++) {
            double dx = xs[j] - xi;
            if (fabs(dx) < min_dx) continue;
            double a = (ys[j] - yi) / dx;
            if (fabs(a) > max_slope) continue;
            double b = yi - a * xi;
            int cnt = 0;
            for (int k = 0; k < n; k++) {
                if (fabs(ys[k] - (a * xs[k] + b)) <= tol) cnt++;
            }
            if (cnt > best_cnt) {
                best_cnt = cnt;
                bi = i;
                bj = j;
            }
        }
    }
    *out_i = bi;
    *out_j = bj;
    return best_cnt;
}

/* Exact 3x3 frequency grid search for transplant._screen_frequencies without large complex temp arrays.
   Uses trig angle-addition: cis(2*pi*(y*(fy+dy*s) + x*(fx+dx*s))) = cis(base) * cis(dy*sy) * cis(dx*sx),
   accumulating in strict double precision (no-fast-math). Returns argmax index in [0..8]. */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
int screen_freq_best(const double *restrict pos, const float *restrict residual, int n,
                     double fy, double fx, double step)
{
    static const double TWO_PI = 6.283185307179586476925286766559;
    double re[9] = {0}, im[9] = {0};
    double s2p = TWO_PI * step;
    double fy2p = TWO_PI * fy, fx2p = TWO_PI * fx;
    for (int k = 0; k < n; k++) {
        double y = pos[2 * k], x = pos[2 * k + 1];
        double r = (double)residual[k];
        double ab = fy2p * y + fx2p * x;
        double ay = s2p * y, ax = s2p * x;
        double cb = cos(ab), sb = sin(ab);
        double cy = cos(ay), sy = sin(ay);
        double cx = cos(ax), sx = sin(ax);
        /* Base scaled by residual: r * exp(i * ab) */
        double rcb = r * cb, rsb = r * sb;
        /* dy = -1, 0, +1: multiply (rcb + i*rsb) by (cy - i*sy), 1, (cy + i*sy) */
        double yr[3] = { rcb * cy + rsb * sy, rcb, rcb * cy - rsb * sy };
        double yi[3] = { rsb * cy - rcb * sy, rsb, rsb * cy + rcb * sy };
        for (int dy = 0; dy < 3; dy++) {
            double br = yr[dy], bi = yi[dy];
            int idx = dy * 3;
            /* dx = -1: * (cx - i*sx) */
            re[idx + 0] += br * cx + bi * sx;
            im[idx + 0] += bi * cx - br * sx;
            /* dx = 0 */
            re[idx + 1] += br;
            im[idx + 1] += bi;
            /* dx = +1: * (cx + i*sx) */
            re[idx + 2] += br * cx - bi * sx;
            im[idx + 2] += bi * cx + br * sx;
        }
    }
    int best = 0;
    double best_p = -1.0;
    for (int k = 0; k < 9; k++) {
        double p = hypot(re[k], im[k]);
        if (p > best_p) {
            best_p = p;
            best = k;
        }
    }
    return best;
}

static int32_t *tls_i32(size_t need)
{
    static __thread int32_t *buf = NULL;
    static __thread size_t cap = 0;
    if (need > cap) {
        free(buf);
        buf = malloc(sizeof(int32_t) * need);
        cap = buf ? need : 0;
    }
    return buf;
}

static inline int32_t uf_find(int32_t *parent, int32_t x)
{
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static inline int32_t uf_union(int32_t *parent, int32_t a, int32_t b)
{
    a = uf_find(parent, a);
    b = uf_find(parent, b);
    if (a == b) return a;
    if (a < b) { parent[b] = a; return a; }
    parent[a] = b;
    return b;
}

/* Exact 2-pass connectedComponentsWithStats on uint8 (pixel >= thresh, or < thresh if invert),
   matching OpenCV's row-major label numbering and [left, top, width, height, area] stats without
   computing centroids. Returns component count (including background 0), or -1 if > max_labels. */
int cc_stats_u8(const uint8_t *restrict img, int h, int w, int thresh, int invert, int conn,
                int32_t *restrict labels, int32_t *restrict stats, int max_labels)
{
    size_t max_runs = (size_t)h * ((size_t)w / 2 + 2) + 4;
    int32_t *scratch = tls_i32(2 * max_runs);
    if (!scratch) return -1;
    int32_t *parent = scratch;
    int32_t *remap = scratch + max_runs;
    int32_t next_lbl = 1;
    parent[0] = 0;

    if (conn == 8) {
        for (int y = 0; y < h; y++) {
            const uint8_t *row = img + (size_t)y * w;
            int32_t *lrow = labels + (size_t)y * w;
            const int32_t *prev = y ? labels + (size_t)(y - 1) * w : NULL;
            for (int x = 0; x < w; x++) {
                int fg = invert ? (row[x] < thresh) : (row[x] >= thresh);
                if (!fg) { lrow[x] = 0; continue; }
                int32_t best = 0;
                if (x > 0 && lrow[x - 1]) best = lrow[x - 1];
                if (prev) {
                    int32_t a = x > 0 ? prev[x - 1] : 0;
                    int32_t b = prev[x];
                    int32_t c = x + 1 < w ? prev[x + 1] : 0;
                    if (a) best = best ? uf_union(parent, best, a) : a;
                    if (b) best = best ? uf_union(parent, best, b) : b;
                    if (c) best = best ? uf_union(parent, best, c) : c;
                }
                if (!best) {
                    best = next_lbl++;
                    parent[best] = best;
                }
                lrow[x] = best;
            }
        }
    } else {
        for (int y = 0; y < h; y++) {
            const uint8_t *row = img + (size_t)y * w;
            int32_t *lrow = labels + (size_t)y * w;
            const int32_t *prev = y ? labels + (size_t)(y - 1) * w : NULL;
            for (int x = 0; x < w; x++) {
                int fg = invert ? (row[x] < thresh) : (row[x] >= thresh);
                if (!fg) { lrow[x] = 0; continue; }
                int32_t best = x > 0 ? lrow[x - 1] : 0;
                int32_t b = prev ? prev[x] : 0;
                if (b) best = best ? uf_union(parent, best, b) : b;
                if (!best) {
                    best = next_lbl++;
                    parent[best] = best;
                }
                lrow[x] = best;
            }
        }
    }

    for (int32_t i = 0; i < next_lbl; i++) remap[i] = 0;
    int32_t n = 1;
    stats[0] = w; stats[1] = h; stats[2] = -1; stats[3] = -1; stats[4] = 0;
    for (int y = 0; y < h; y++) {
        int32_t *lrow = labels + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            int32_t v = lrow[x];
            if (!v) {
                if (x < stats[0]) stats[0] = x;
                if (y < stats[1]) stats[1] = y;
                if (x > stats[2]) stats[2] = x;
                if (y > stats[3]) stats[3] = y;
                stats[4]++;
                continue;
            }
            int32_t r = uf_find(parent, v);
            int32_t id = remap[r];
            if (!id) {
                if (n >= max_labels) return -1;
                id = n++;
                remap[r] = id;
                int32_t *st = stats + (size_t)id * 5;
                st[0] = x; st[1] = y; st[2] = x; st[3] = y; st[4] = 1;
            } else {
                int32_t *st = stats + (size_t)id * 5;
                if (x < st[0]) st[0] = x;
                if (x > st[2]) st[2] = x;
                if (y > st[3]) st[3] = y;
                st[4]++;
            }
            lrow[x] = id;
        }
    }
    if (stats[4] == 0) {
        stats[0] = 0; stats[1] = 0; stats[2] = 0; stats[3] = 0;
    } else {
        stats[2] = stats[2] - stats[0] + 1;
        stats[3] = stats[3] - stats[1] + 1;
    }
    for (int32_t id = 1; id < n; id++) {
        int32_t *st = stats + (size_t)id * 5;
        st[2] = st[2] - st[0] + 1;
        st[3] = st[3] - st[1] + 1;
    }
    return n;
}
