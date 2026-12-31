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
    int j;
    int c1_lo, c1_hi;
    int c2_lo, c2_hi;
} MaskedRow;

typedef struct {
    int which;
    int r0, r1, c0, c1;
    double tsum;
    double share;
} MaskedBlk;

static inline __attribute__((always_inline)) float misfit_masked(
    const float *restrict im1, const float *restrict t1, const float *restrict w1,
    const float *restrict im2, const float *restrict t2, const float *restrict w2,
    int stride, int size, const MaskedRow *restrict mrows, int nrows,
    float limit, int ties, float *first)
{
    float sum = 0, one = 0;
    for (int k = 0; k < nrows && (sum < limit || (ties && sum == limit)); k++) {
        int j = mrows[k].j;
        float s = 0, r = 0;
        int c1_lo = mrows[k].c1_lo, c1_hi = mrows[k].c1_hi;
        if (c1_lo < c1_hi) {
            const float *restrict p = im1 + (size_t)j * stride;
            const float *restrict a = t1 + j * size;
            const float *restrict v = w1 + j * size;
            for (int i = c1_lo; i < c1_hi; i++) {
                float d = p[i] - a[i];
                s += v[i] * d * d;
            }
        }
        int c2_lo = mrows[k].c2_lo, c2_hi = mrows[k].c2_hi;
        if (c2_lo < c2_hi) {
            const float *restrict q = im2 + (size_t)j * stride;
            const float *restrict b = t2 + j * size;
            const float *restrict w = w2 + j * size;
            for (int i = c2_lo; i < c2_hi; i++) {
                float e = q[i] - b[i];
                r += w[i] * e * e;
            }
        }
        one += s;
        sum += s + r;
    }
    *first = one;
    return sum;
}

static inline __attribute__((always_inline)) int reject_masked(
    const double *restrict all1, int stride1, const double *restrict all2, int stride2,
    int y, int x, const MaskedBlk *restrict blks, int nblks, float best)
{
    double lim = ((double)best + 0.01) * (1.0 / 0.9995);
    double acc = 0.0;
    for (int k = 0; k < nblks; k++) {
        const MaskedBlk *b = blks + k;
        const double *all = b->which ? all2 : all1;
        int st = b->which ? stride2 : stride1;
        const double *ra = all + (size_t)(y + b->r0) * st;
        const double *rb = all + (size_t)(y + b->r1) * st;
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
    MaskedRow mrows[256];
    int nmrows = 0;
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
    if (same) {
        /* Rows far apart first, since neighbours say the same. */
        for (int gap = 8; gap; gap /= 2)
            for (int j = gap == 8 ? 0 : gap; j < size; j += gap == 8 ? 8 : 2 * gap)
                order[n++] = j;
    } else {
        /* Masked patch: put heaviest rows first and trim each row to its non-zero column span. */
        float rw[256];
        for (int j = 0; j < size; j++) {
            float s = 0.0f;
            for (int i = 0; i < size; i++) s += w1[j * size + i] + w2[j * size + i];
            rw[j] = s;
            order[j] = j;
        }
        for (int i = 1; i < size; i++) {
            int key = order[i]; float kw = rw[key]; int j = i - 1;
            while (j >= 0 && rw[order[j]] < kw) { order[j + 1] = order[j]; j--; }
            order[j + 1] = key;
        }
        for (int k = 0; k < size; k++) {
            int j = order[k];
            if (rw[j] <= 0.0f) continue;
            int c1_lo = size, c1_hi = 0, c2_lo = size, c2_hi = 0;
            const float *v = w1 + j * size, *w = w2 + j * size;
            for (int i = 0; i < size; i++) {
                if (v[i] > 0.0f) { if (i < c1_lo) c1_lo = i; c1_hi = i + 1; }
                if (w[i] > 0.0f) { if (i < c2_lo) c2_lo = i; c2_hi = i + 1; }
            }
            mrows[nmrows++] = (MaskedRow){j, c1_lo, c1_hi, c2_lo, c2_hi};
        }
    }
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
            if (all) {
                r0 = all + (size_t)(y + cut[0]) * istride;
                r1 = all + (size_t)(y + cut[1]) * istride;
                r2 = all + (size_t)(y + cut[2]) * istride;
                r3 = all + (size_t)(y + cut[3]) * istride;
                r4 = all + (size_t)(y + cut[4]) * istride;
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
                    reject_masked(pre_all1, pre_stride1, pre_all2, pre_stride2, y, x, mblks, nmblks, best))
                    continue;
                size_t at = (size_t)y * stride + x;
                /* Of equal places the first counts. */
                int ties = y < where[0] || (y == where[0] && x < where[1]);
                if (best == 0 && !ties) {
                    if (pass)
                        goto done;
                    continue;
                }
                float sum;
                if (!same) {
                    sum = misfit_masked(im1 + at, t1, w1, im2 + at, t2, w2, stride, size, mrows, nmrows, best, ties, &one);
                } else {
                    sum = has_w2
                        ? misfit(im1 + at, t1, w1, im2 + at, t2, w2, stride, size, order, best, ties, &one)
                        : misfit_one(im1 + at, t1, w1, stride, size, order, best, ties, &one);
                }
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

/* cv2.GaussianBlur of a small picture, borders mirrored without repeating the edge. room holds w * h + w + 2 * reach. */
static void blur_small(const float *restrict in, float *restrict out, int w, int h, double sigma, float *restrict room)
{
    if (sigma < 0.3) sigma = 0.3;
    int n = (int)lrint(sigma * 8 + 1) | 1, reach = n / 2;
    float k[64];
    double sum = 0;
    if (reach > 63) reach = 63;
    for (int i = 0; i <= reach; i++) sum += (i ? 2 : 1) * exp(-i * i / (2 * sigma * sigma));
    for (int i = 0; i <= reach; i++) k[i] = (float)(exp(-i * i / (2 * sigma * sigma)) / sum);
    float *line = room + (size_t)w * h;
    for (int y = 0; y < h; y++) {
        const float *row = in + (size_t)y * w;
        float *to = room + (size_t)y * w;
        for (int x = -reach; x < w + reach; x++) line[x + reach] = row[mirrored(x, w)];
        const float *mid = line + reach;
        for (int x = 0; x < w; x++) to[x] = mid[x] * k[0];
        for (int i = 1; i <= reach; i++) {
            const float *a = mid - i, *b = mid + i; float f = k[i];
            for (int x = 0; x < w; x++) to[x] += (a[x] + b[x]) * f;
        }
    }
    for (int y = 0; y < h; y++) {
        float *to = out + (size_t)y * w;
        const float *mid = room + (size_t)y * w;
        for (int x = 0; x < w; x++) to[x] = mid[x] * k[0];
        for (int i = 1; i <= reach; i++) {
            const float *a = room + (size_t)mirrored(y - i, h) * w, *b = room + (size_t)mirrored(y + i, h) * w; float f = k[i];
            for (int x = 0; x < w; x++) to[x] += (a[x] + b[x]) * f;
        }
    }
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
void word_look(const float *const *fields, const int *widths, const int *heights, const double *left, const double *top,
               int count, int pad, int height, int width, int scale, const int *window, const double *p,
               const int *near, const float *want, int points, float *f, const double *steps, double f_scale,
               double *g, double *G)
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
    }
    if (!wl_buf) return;
    word_look_work(fields, widths, heights, left, top, count, pad, height, width, scale, window, p,
                   near, want, points, f, steps, f_scale, g, G, wl_buf, wl_buf + cneed, 0);
}

/* Exact half-pixel bilinear sample of a (ah x aw) at (x0 + half_x*0.5, y0 + half_y*0.5), border replicated,
   for the 9 subpixel moves of letter_check.fit. Writes the lowest-energy gap into out. */
__attribute__((optimize("no-fast-math")))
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

/* Linear interpolation into a 256-entry table indexed by 0..255, matching np.interp(x, np.arange(256), fp). */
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
            double f = v - (double)k;
            out[i] = fp[k] + f * (fp[k + 1] - fp[k]);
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

/* Cosine similarity of two float32 arrays, single pass. */
double cosine_f32(const float *restrict a, const float *restrict b, size_t n)
{
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double av = a[i], bv = b[i];
        ab += av * bv;
        aa += av * av;
        bb += bv * bv;
    }
    double denom = sqrt(aa * bb);
    return ab / (denom > 1.0 ? denom : 1.0);
}

double cosine_f32_norm(const float *restrict a, const float *restrict b, size_t n, double bb)
{
    double ab = 0.0, aa = 0.0;
    for (size_t i = 0; i < n; i++) {
        double av = a[i], bv = b[i];
        ab += av * bv;
        aa += av * av;
    }
    double denom = sqrt(aa * bb);
    return ab / (denom > 1.0 ? denom : 1.0);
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

/* cosine(GaussianBlur(mask.astype(f32), (0,0), sigma), target) for uint8 mask. */
double blur_cosine_u8(const uint8_t *restrict mask, int h, int w, double sigma,
                      const float *restrict target, double target_norm)
{
    size_t sz = (size_t)h * w;
    float *buf = tls_buf(3 * sz + (size_t)w + 140);
    if (!buf) return 0.0;
    float *in = buf, *out = buf + sz, *room = out + sz;
    for (size_t i = 0; i < sz; i++) in[i] = (float)mask[i];
    float k[64];
    int reach;
    gauss_kernel(sigma, k, &reach);
    blur_with_kernel(in, out, w, h, k, reach, room);
    return cosine_f32_norm(out, target, sz, target_norm);
}

/* Best (score, sigma) across several sigmas for vector_type._fit scan_score(). */
double scan_score_u8(const uint8_t *restrict mask, int h, int w, const double *sigmas, int n_sigmas,
                     const float *restrict target, double target_norm, double *best_sigma)
{
    size_t sz = (size_t)h * w;
    float *buf = tls_buf(3 * sz + (size_t)w + 140);
    if (!buf) return 0.0;
    float *in = buf, *out = buf + sz, *room = out + sz;
    for (size_t i = 0; i < sz; i++) in[i] = (float)mask[i];
    double best = -1.0;
    *best_sigma = sigmas[0];
    for (int s = 0; s < n_sigmas; s++) {
        float k[64];
        int reach;
        gauss_kernel(sigmas[s], k, &reach);
        blur_with_kernel(in, out, w, h, k, reach, room);
        double v = cosine_f32_norm(out, target, sz, target_norm);
        if (s == 0 || v > best || (v == best && sigmas[s] > *best_sigma)) {
            best = v;
            *best_sigma = sigmas[s];
        }
    }
    return best;
}

/* Exact OpenCV axis-aligned uint8 warpAffine + GaussianBlur + cosine for one (x, y, w, h) box. */
static double likeness_one(const uint8_t *restrict tile, int th, int tw, int rh, int rw,
                           const float *p, const float *k, int reach,
                           const float *restrict target, double target_norm,
                           float *warped, float *blurred, float *room, int *ix_tab, int *fx_tab)
{
    float sx = p[2] / (float)tw, sy = p[3] / (float)th;
    float tx = p[0] + 0.5f * sx - 0.5f, ty = p[1] + 0.5f * sy - 0.5f;
    double inv_sx = 1.0 / (double)sx, inv_sy = 1.0 / (double)sy;
    double inv_tx = -(double)tx * inv_sx, inv_ty = -(double)ty * inv_sy;
    int bdelta_x = (int)lrint(inv_tx * 1024.0) + 16;
    for (int x = 0; x < rw; x++) {
        int vx = ((int)lrint(inv_sx * (double)x * 1024.0) + bdelta_x) >> 5;
        ix_tab[x] = vx >> 5;
        fx_tab[x] = vx & 31;
    }
    for (int y = 0; y < rh; y++) {
        int vy = ((int)lrint((inv_sy * (double)y + inv_ty) * 1024.0) + 16) >> 5;
        int iy = vy >> 5, fy = vy & 31;
        float *dst = warped + (size_t)y * rw;
        if (iy < -1 || iy >= th) {
            memset(dst, 0, sizeof(float) * (size_t)rw);
            continue;
        }
        int y0_ok = (iy >= 0), y1_ok = (iy + 1 < th);
        const uint8_t *r0 = y0_ok ? tile + (size_t)iy * tw : NULL;
        const uint8_t *r1 = y1_ok ? tile + (size_t)(iy + 1) * tw : NULL;
        int fy0 = 32 - fy;
        for (int x = 0; x < rw; x++) {
            int ix = ix_tab[x];
            if (ix < -1 || ix >= tw) {
                dst[x] = 0.0f;
                continue;
            }
            int fx = fx_tab[x], fx0 = 32 - fx;
            if (y0_ok && y1_ok && ix >= 0 && ix + 1 < tw) {
                int v = (r0[ix] * fx0 + r0[ix + 1] * fx) * fy0
                      + (r1[ix] * fx0 + r1[ix + 1] * fx) * fy;
                dst[x] = (float)((v + 512) >> 10);
            } else {
                int x0_ok = (ix >= 0), x1_ok = (ix + 1 < tw);
                int p00 = (y0_ok && x0_ok) ? r0[ix] : 0;
                int p01 = (y0_ok && x1_ok) ? r0[ix + 1] : 0;
                int p10 = (y1_ok && x0_ok) ? r1[ix] : 0;
                int p11 = (y1_ok && x1_ok) ? r1[ix + 1] : 0;
                int v = (p00 * fx0 + p01 * fx) * fy0 + (p10 * fx0 + p11 * fx) * fy;
                dst[x] = (float)((v + 512) >> 10);
            }
        }
    }
    blur_with_kernel(warped, blurred, rw, rh, k, reach, room);
    return cosine_f32_norm(blurred, target, (size_t)rh * rw, target_norm);
}

/* Complete 12-axis coordinate descent of vector_type._fit in one C call. */
void fit_box(const uint8_t *restrict tile, int th, int tw, const float *restrict target,
             int rh, int rw, double sigma, double target_norm, float *params)
{
    size_t sz = (size_t)rh * rw;
    float *buf = tls_buf(3 * sz + (size_t)rw + 140);
    int *itab = malloc(sizeof(int) * (size_t)rw * 2);
    if (!buf || !itab) { free(itab); return; }
    float *warped = buf, *blurred = warped + sz, *room = blurred + sz;
    int *ix_tab = itab, *fx_tab = itab + rw;
    float k[64];
    int reach;
    gauss_kernel(sigma, k, &reach);
    double cur = likeness_one(tile, th, tw, rh, rw, params, k, reach, target, target_norm,
                              warped, blurred, room, ix_tab, fx_tab);
    const float steps[3] = {1.0f, 0.5f, 0.25f};
    const int axes[4] = {0, 2, 1, 3};
    for (int si = 0; si < 3; si++) {
        float step = steps[si];
        for (int ai = 0; ai < 4; ai++) {
            int axis = axes[ai];
            float p_lo[4], p_hi[4];
            memcpy(p_lo, params, sizeof p_lo);
            memcpy(p_hi, params, sizeof p_hi);
            p_lo[axis] -= step;
            p_hi[axis] += step;
            if (axis >= 2) {
                p_lo[axis - 2] += 0.5f * step;
                p_hi[axis - 2] -= 0.5f * step;
            }
            double s_lo = likeness_one(tile, th, tw, rh, rw, p_lo, k, reach, target, target_norm,
                                       warped, blurred, room, ix_tab, fx_tab);
            double s_hi = likeness_one(tile, th, tw, rh, rw, p_hi, k, reach, target, target_norm,
                                       warped, blurred, room, ix_tab, fx_tab);
            /* Match Python max([p_lo, params, p_hi], key=estimate): first max wins. */
            if (s_lo >= cur && s_lo >= s_hi) {
                memcpy(params, p_lo, sizeof p_lo);
                cur = s_lo;
            } else if (s_hi > cur) {
                memcpy(params, p_hi, sizeof p_hi);
                cur = s_hi;
            }
        }
    }
    free(itab);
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
            if (sy == cached_sy) {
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

/* Exact OpenCV uint8 GaussianBlur((5,5), 0.7) -> float32 -> cosine_f32_norm. */
static double blur5_07_cosine(const uint8_t *restrict stamp, int h, int w,
                              const float *restrict ref, double ref_norm)
{
    static const int K[5] = {2, 53, 146, 53, 2};
    /* Horizontal pass into int32 buffer (reusing tls_buf as int32). */
    int *tmp = (int *)tls_buf((size_t)h * w + (size_t)w + 8);
    if (!tmp) return 0.0;
    int *row_pad = tmp + (size_t)h * w;
    for (int y = 0; y < h; y++) {
        const uint8_t *s = stamp + (size_t)y * w;
        for (int x = -2; x < w + 2; x++) row_pad[x + 2] = (int)s[mirrored(x, w)];
        const int *m = row_pad + 2;
        int *d = tmp + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            d[x] = 2 * (m[x - 2] + m[x + 2]) + 53 * (m[x - 1] + m[x + 1]) + 146 * m[x];
        }
    }
    double ab = 0.0, aa = 0.0;
    for (int y = 0; y < h; y++) {
        const int *r0 = tmp + (size_t)mirrored(y - 2, h) * w;
        const int *r1 = tmp + (size_t)mirrored(y - 1, h) * w;
        const int *r2 = tmp + (size_t)y * w;
        const int *r3 = tmp + (size_t)mirrored(y + 1, h) * w;
        const int *r4 = tmp + (size_t)mirrored(y + 2, h) * w;
        const float *rf = ref + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            int v = (2 * (r0[x] + r4[x]) + 53 * (r1[x] + r3[x]) + 146 * r2[x] + 32768) >> 16;
            if (v < 0) v = 0; else if (v > 255) v = 255;
            double av = (double)v, bv = (double)rf[x];
            ab += av * bv;
            aa += av * av;
        }
    }
    (void)K;
    double denom = sqrt(aa * ref_norm);
    return ab / (denom > 1.0 ? denom : 1.0);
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
        return blur5_07_cosine(stamp, dst_h, dst_w, ref, ref_norm);
    }
    return blur_cosine_u8(stamp, dst_h, dst_w, sigma, ref, ref_norm);
}

/* Fused resize(tile -> (w,h)) + place at (x,y) on (rh,rw) + GaussianBlur(sigma) + cosine(target).
   Only blurs and dots the active window [y-reach..y+h+reach, x-reach..x+w+reach].
   Returns -2.0 if upsampling fallback needed. */
double score_tile_box(const uint8_t *restrict tile, int th, int tw,
                      int x, int y, int w, int h, int rh, int rw,
                      double sigma, const float *restrict target, double target_norm)
{
    if (tw < w || th < h || w <= 0 || h <= 0) return -2.0;
    uint8_t *stamp = tls_u8((size_t)w * h);
    if (!stamp || !resize_area_u8(tile, th, tw, stamp, h, w)) return -2.0;
    float k[64];
    int reach;
    gauss_kernel(sigma, k, &reach);
    int rx0 = x - reach; if (rx0 < 0) rx0 = 0;
    int ry0 = y - reach; if (ry0 < 0) ry0 = 0;
    int rx1 = x + w + reach; if (rx1 > rw) rx1 = rw;
    int ry1 = y + h + reach; if (ry1 > rh) ry1 = rh;
    int aw = rx1 - rx0, ah = ry1 - ry0;
    /* Horizontal blur is only non-zero for rows in [y .. y+h). */
    float *buf = tls_buf((size_t)h * aw + (size_t)aw + (size_t)rw + 140);
    if (!buf) return -2.0;
    float *hblur = buf;
    float *line = hblur + (size_t)h * aw;
    for (int r = 0; r < h; r++) {
        const uint8_t *srow = stamp + (size_t)r * w;
        /* Fill mirrored horizontal strip covering [rx0 - reach .. rx1 + reach). */
        int lx0 = rx0 - reach, lx1 = rx1 + reach;
        for (int gx = lx0; gx < lx1; gx++) {
            int mx = mirrored(gx, rw);
            line[gx - lx0] = (mx >= x && mx < x + w) ? (float)srow[mx - x] : 0.0f;
        }
        const float *mid = line + reach;
        float *to = hblur + (size_t)r * aw;
        float k0 = k[0];
        for (int j = 0; j < aw; j++) to[j] = mid[j] * k0;
        for (int i = 1; i <= reach; i++) {
            const float *a = mid - i, *b = mid + i;
            float f = k[i];
            for (int j = 0; j < aw; j++) to[j] += (a[j] + b[j]) * f;
        }
    }
    double ab = 0.0, aa = 0.0;
    float *out_row = line;
    for (int gy = ry0; gy < ry1; gy++) {
        int cy = gy - y;
        if (cy >= 0 && cy < h) {
            const float *mid = hblur + (size_t)cy * aw;
            float k0 = k[0];
            for (int j = 0; j < aw; j++) out_row[j] = mid[j] * k0;
        } else {
            memset(out_row, 0, sizeof(float) * (size_t)aw);
        }
        for (int i = 1; i <= reach; i++) {
            int m1 = mirrored(gy - i, rh) - y;
            int m2 = mirrored(gy + i, rh) - y;
            float f = k[i];
            if (m1 >= 0 && m1 < h && m2 >= 0 && m2 < h) {
                const float *a = hblur + (size_t)m1 * aw;
                const float *b = hblur + (size_t)m2 * aw;
                for (int j = 0; j < aw; j++) out_row[j] += (a[j] + b[j]) * f;
            } else if (m1 >= 0 && m1 < h) {
                const float *a = hblur + (size_t)m1 * aw;
                for (int j = 0; j < aw; j++) out_row[j] += a[j] * f;
            } else if (m2 >= 0 && m2 < h) {
                const float *b = hblur + (size_t)m2 * aw;
                for (int j = 0; j < aw; j++) out_row[j] += b[j] * f;
            }
        }
        const float *trow = target + (size_t)gy * rw + rx0;
        for (int j = 0; j < aw; j++) {
            double av = out_row[j], bv = trow[j];
            ab += av * bv;
            aa += av * av;
        }
    }
    double denom = sqrt(aa * target_norm);
    return ab / (denom > 1.0 ? denom : 1.0);
}

/* Exact block_type.agreement(cover, target, sigma): 9x9 dilate(>0.3) + GaussianBlur(sigma) + cosine. */
double agreement_f32(const float *restrict cover, const float *restrict target, int h, int w, double sigma)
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
    if (y1 < y0) return 0.0;
    int dy0 = y0 - 4; if (dy0 < 0) dy0 = 0;
    int dy1 = y1 + 5; if (dy1 > h) dy1 = h;
    int dx0 = x0 - 4; if (dx0 < 0) dx0 = 0;
    int dx1 = x1 + 5; if (dx1 > w) dx1 = w;
    int dh = dy1 - dy0, dw = dx1 - dx0;

    float k[64];
    int reach;
    gauss_kernel(sigma, k, &reach);
    int by0 = dy0 - reach; if (by0 < 0) by0 = 0;
    int by1 = dy1 + reach; if (by1 > h) by1 = h;
    int bh = by1 - by0;

    /* Scratch: near_h (dh * dw u8) + near (dh * dw u8) via tls_u8, hblur (bh * dw) + line via tls_buf. */
    uint8_t *nbuf = tls_u8((size_t)dh * dw * 2);
    float *fbuf = tls_buf((size_t)bh * dw + (size_t)dw + (size_t)w + 140);
    if (!nbuf || !fbuf) return 0.0;
    uint8_t *near_h = nbuf, *near = nbuf + (size_t)dh * dw;
    float *hblur = fbuf, *line = hblur + (size_t)bh * dw;

    /* Separable 9x9 dilation of (cover > 0.3f) on [dy0..dy1, dx0..dx1]. */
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
        near[j] = (uint8_t)(cnt > 0);
        for (int r = 1; r < dh; r++) {
            if (r - 5 >= 0) cnt -= near_h[(size_t)(r - 5) * dw + j];
            if (r + 4 < dh) cnt += near_h[(size_t)(r + 4) * dw + j];
            near[(size_t)r * dw + j] = (uint8_t)(cnt > 0);
        }
    }

    /* Horizontal Gaussian blur on rows [by0..by1) for cols [dx0..dx1), respecting full-image mirror. */
    int lx0 = dx0 - reach, lx1 = dx1 + reach;
    for (int gy = by0; gy < by1; gy++) {
        const float *crow = cover + (size_t)gy * w;
        for (int gx = lx0; gx < lx1; gx++) line[gx - lx0] = crow[mirrored(gx, w)];
        const float *mid = line + reach;
        float *to = hblur + (size_t)(gy - by0) * dw;
        float k0 = k[0];
        for (int j = 0; j < dw; j++) to[j] = mid[j] * k0;
        for (int i = 1; i <= reach; i++) {
            const float *a = mid - i, *b = mid + i;
            float f = k[i];
            for (int j = 0; j < dw; j++) to[j] += (a[j] + b[j]) * f;
        }
    }

    /* Vertical Gaussian blur on [dy0..dy1) + cosine over near pixels. */
    double ab = 0.0, aa = 0.0, bb = 0.0;
    float *out_row = line;
    for (int gy = dy0; gy < dy1; gy++) {
        const float *mid = hblur + (size_t)(gy - by0) * dw;
        float k0 = k[0];
        for (int j = 0; j < dw; j++) out_row[j] = mid[j] * k0;
        for (int i = 1; i <= reach; i++) {
            int m1 = mirrored(gy - i, h) - by0;
            int m2 = mirrored(gy + i, h) - by0;
            const float *a = hblur + (size_t)m1 * dw;
            const float *b = hblur + (size_t)m2 * dw;
            float f = k[i];
            for (int j = 0; j < dw; j++) out_row[j] += (a[j] + b[j]) * f;
        }
        const uint8_t *nr = near + (size_t)(gy - dy0) * dw;
        const float *tr = target + (size_t)gy * w + dx0;
        for (int j = 0; j < dw; j++) {
            if (nr[j]) {
                double av = out_row[j], bv = tr[j];
                ab += av * bv;
                aa += av * av;
                bb += bv * bv;
            }
        }
    }
    double denom = sqrt(aa * bb);
    return ab / (denom > 1.0 ? denom : 1.0);
}

/* 8x8 symmetric eigendecomposition via Jacobi rotations (descending eigenvalues). */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static void eigh8_desc(const double *H, double *evals, double *V)
{
    double A[64];
    memcpy(A, H, sizeof A);
    memset(V, 0, sizeof(double) * 64);
    for (int i = 0; i < 8; i++) V[i * 8 + i] = 1.0;

    for (int sweep = 0; sweep < 50; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 7; p++)
            for (int q = p + 1; q < 8; q++)
                off += A[p * 8 + q] * A[p * 8 + q];
        if (off < 1e-30) break;
        for (int p = 0; p < 7; p++) {
            for (int q = p + 1; q < 8; q++) {
                double apq = A[p * 8 + q];
                if (fabs(apq) < 1e-16 * sqrt(fabs(A[p * 8 + p] * A[q * 8 + q]) + 1e-300)) continue;
                double tau = (A[q * 8 + q] - A[p * 8 + p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau))
                                        : -1.0 / (-tau + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p * 8 + p] - t * apq;
                double aqq = A[q * 8 + q] + t * apq;
                A[p * 8 + p] = app;
                A[q * 8 + q] = aqq;
                A[p * 8 + q] = A[q * 8 + p] = 0.0;
                for (int r = 0; r < 8; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[r * 8 + p], arq = A[r * 8 + q];
                    A[r * 8 + p] = A[p * 8 + r] = c * arp - s * arq;
                    A[r * 8 + q] = A[q * 8 + r] = s * arp + c * arq;
                }
                for (int r = 0; r < 8; r++) {
                    double vrp = V[r * 8 + p], vrq = V[r * 8 + q];
                    V[r * 8 + p] = c * vrp - s * vrq;
                    V[r * 8 + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < 8; i++) evals[i] = A[i * 8 + i];
    /* Sort descending by eigenvalue. */
    for (int i = 0; i < 7; i++) {
        int best = i;
        for (int j = i + 1; j < 8; j++)
            if (evals[j] > evals[best]) best = j;
        if (best != i) {
            double tmp = evals[i]; evals[i] = evals[best]; evals[best] = tmp;
            for (int r = 0; r < 8; r++) {
                tmp = V[r * 8 + i]; V[r * 8 + i] = V[r * 8 + best]; V[r * 8 + best] = tmp;
            }
        }
    }
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double norm8(const double *a)
{
    double s = 0.0;
    for (int i = 0; i < 8; i++) s += a[i] * a[i];
    return sqrt(s);
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double dot8(const double *a, const double *b)
{
    double s = 0.0;
    for (int i = 0; i < 8; i++) s += a[i] * b[i];
    return s;
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double quad8(const double *s, const double *H, const double *g_h)
{
    double q = 0.0;
    for (int i = 0; i < 8; i++) {
        double hs = 0.0;
        for (int j = 0; j < 8; j++) hs += H[i * 8 + j] * s[j];
        q += 0.5 * s[i] * hs + s[i] * g_h[i];
    }
    return q;
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double bound_step8(const double *x, const double *s, const double *low, const double *high, int *hits)
{
    double steps[8], least = INFINITY;
    for (int i = 0; i < 8; i++) {
        if (s[i] != 0.0) {
            double a = (low[i] - x[i]) / s[i], b = (high[i] - x[i]) / s[i];
            steps[i] = a > b ? a : b;
        } else {
            steps[i] = INFINITY;
        }
        if (steps[i] < least) least = steps[i];
    }
    if (hits) {
        for (int i = 0; i < 8; i++) hits[i] = (steps[i] == least);
    }
    return least;
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static void lowest_parabola(double a, double b, double lo, double hi, double c, double *best_t, double *best_v)
{
    double places[3] = {lo, hi, 0.0};
    int n = 2;
    if (a != 0.0) {
        double turn = -0.5 * b / a;
        if (lo < turn && turn < hi) places[n++] = turn;
    }
    int bi = 0;
    double bv = places[0] * (a * places[0] + b) + c;
    for (int i = 1; i < n; i++) {
        double v = places[i] * (a * places[i] + b) + c;
        if (v < bv) { bv = v; bi = i; }
    }
    *best_t = places[bi];
    *best_v = bv;
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double inside_trust8(const double *uf, const double *s, const double *V, int rows,
                            double radius, double alpha, double *p_out)
{
    const double EPS = 2.220446049250313e-16;
    double suf[8];
    for (int i = 0; i < 8; i++) suf[i] = s[i] * uf[i];
    int full = s[7] > EPS * (double)rows * s[0];
    if (full) {
        double tmp[8];
        for (int i = 0; i < 8; i++) tmp[i] = uf[i] / s[i];
        for (int r = 0; r < 8; r++) {
            double v = 0.0;
            for (int c = 0; c < 8; c++) v += V[r * 8 + c] * tmp[c];
            p_out[r] = -v;
        }
        if (norm8(p_out) <= radius) return 0.0;
    }
    double upper = norm8(suf) / radius, lower = 0.0;
    if (full) {
        double d2[8], q[8];
        for (int i = 0; i < 8; i++) { d2[i] = s[i] * s[i]; q[i] = suf[i] / d2[i]; }
        double sz = norm8(q), phi = sz - radius, slp = 0.0;
        for (int i = 0; i < 8; i++) slp += suf[i] * suf[i] / (d2[i] * d2[i] * d2[i]);
        slp = -slp / sz;
        lower = -phi / slp;
    } else if (alpha == 0.0) {
        double g = sqrt(lower * upper);
        alpha = 0.001 * upper > g ? 0.001 * upper : g;
    }
    for (int it = 0; it < 10; it++) {
        if (alpha < lower || alpha > upper) {
            double g = sqrt(lower * upper);
            alpha = 0.001 * upper > g ? 0.001 * upper : g;
        }
        double q[8], slp = 0.0;
        for (int i = 0; i < 8; i++) {
            double den = s[i] * s[i] + alpha;
            q[i] = suf[i] / den;
            slp += suf[i] * suf[i] / (den * den * den);
        }
        double sz = norm8(q), phi = sz - radius;
        slp = -slp / sz;
        if (phi < 0.0) upper = alpha;
        double ratio = phi / slp;
        if (alpha - ratio > lower) lower = alpha - ratio;
        alpha -= (phi + radius) * ratio / radius;
        if (fabs(phi) < 0.01 * radius) break;
    }
    double tmp[8];
    for (int i = 0; i < 8; i++) tmp[i] = suf[i] / (s[i] * s[i] + alpha);
    for (int r = 0; r < 8; r++) {
        double v = 0.0;
        for (int c = 0; c < 8; c++) v += V[r * 8 + c] * tmp[c];
        p_out[r] = -v;
    }
    double pn = norm8(p_out);
    for (int i = 0; i < 8; i++) p_out[i] *= radius / pn;
    return alpha;
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double choose8(const double *x, const double *H, const double *g_h,
                      const double *p_in, const double *ph_in, const double *d,
                      double radius, const double *low, const double *high, double theta,
                      double *step_out, double *step_h_out)
{
    int inside = 1;
    for (int i = 0; i < 8; i++) {
        double v = x[i] + p_in[i];
        if (v < low[i] || v > high[i]) { inside = 0; break; }
    }
    if (inside) {
        memcpy(step_out, p_in, sizeof(double) * 8);
        memcpy(step_h_out, ph_in, sizeof(double) * 8);
        return -quad8(ph_in, H, g_h);
    }
    int hits[8];
    double stride = bound_step8(x, p_in, low, high, hits);
    double r_h[8], r[8], p[8], p_h[8], xp[8];
    for (int i = 0; i < 8; i++) {
        r_h[i] = hits[i] ? -ph_in[i] : ph_in[i];
        r[i] = d[i] * r_h[i];
        p[i] = p_in[i] * stride;
        p_h[i] = ph_in[i] * stride;
        xp[i] = x[i] + p[i];
    }
    double a = dot8(r_h, r_h), b = dot8(p_h, r_h), c = dot8(p_h, p_h) - radius * radius;
    double disc = b * b - a * c;
    double q = -(b + copysign(sqrt(disc > 0.0 ? disc : 0.0), b));
    double t1 = q / a, t2 = c / q;
    double to_trust = t1 > t2 ? t1 : t2;
    double to_bound = bound_step8(xp, r, low, high, NULL);
    double r_stride = to_bound < to_trust ? to_bound : to_trust;
    double first = 0.0, last = -1.0;
    if (r_stride > 0.0) {
        first = (1.0 - theta) * stride / r_stride;
        last = (r_stride == to_bound) ? theta * to_bound : to_trust;
    }
    double r_value = INFINITY;
    if (first <= last) {
        double Hrh[8];
        for (int i = 0; i < 8; i++) {
            double s = 0.0;
            for (int j = 0; j < 8; j++) s += H[i * 8 + j] * r_h[j];
            Hrh[i] = s;
        }
        double pa = 0.5 * dot8(r_h, Hrh);
        double pb = dot8(g_h, r_h) + dot8(p_h, Hrh);
        lowest_parabola(pa, pb, first, last, quad8(p_h, H, g_h), &r_stride, &r_value);
        for (int i = 0; i < 8; i++) {
            r_h[i] = r_h[i] * r_stride + p_h[i];
            r[i] = r_h[i] * d[i];
        }
    }
    for (int i = 0; i < 8; i++) { p[i] *= theta; p_h[i] *= theta; }
    double p_value = quad8(p_h, H, g_h);
    double down_h[8], down[8], Hdh[8];
    for (int i = 0; i < 8; i++) { down_h[i] = -g_h[i]; down[i] = d[i] * down_h[i]; }
    to_trust = radius / norm8(down_h);
    to_bound = bound_step8(x, down, low, high, NULL);
    stride = to_bound < to_trust ? theta * to_bound : to_trust;
    for (int i = 0; i < 8; i++) {
        double s = 0.0;
        for (int j = 0; j < 8; j++) s += H[i * 8 + j] * down_h[j];
        Hdh[i] = s;
    }
    double down_value;
    lowest_parabola(0.5 * dot8(down_h, Hdh), dot8(g_h, down_h), 0.0, stride, 0.0, &stride, &down_value);
    if (p_value < r_value && p_value < down_value) {
        memcpy(step_out, p, sizeof p);
        memcpy(step_h_out, p_h, sizeof p_h);
        return -p_value;
    }
    if (r_value < p_value && r_value < down_value) {
        memcpy(step_out, r, sizeof r);
        memcpy(step_h_out, r_h, sizeof r_h);
        return -r_value;
    }
    for (int i = 0; i < 8; i++) {
        step_out[i] = down[i] * stride;
        step_h_out[i] = down_h[i] * stride;
    }
    return -down_value;
}

__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
static double soft_l1_loss(const float *f, int n, double f_scale)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double r = (double)f[i] / f_scale;
        sum += sqrt(1.0 + r * r) - 1.0;
    }
    return f_scale * f_scale * sum;
}

/* Complete 8-parameter bounded_fit.solve loop for word_look in C (zero Python/NumPy dispatch). */
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
void solve_word(const float *const *fields, const int *widths, const int *heights,
                const double *left, const double *top, int count, int pad,
                int height, int width, int scale, const int *window,
                const int *near, const float *want, int points,
                double *x, const double *low, const double *high,
                const double *scale_v, double f_scale, int most, const double *steps)
{
    static __thread float *sw_buf = NULL;
    static __thread size_t sw_cap = 0;
    int h = window[2] - window[0], w = window[3] - window[1];
    size_t sz = (size_t)w * h;
    size_t cneed = sz * scale * scale + 3 * sz + (size_t)w + 200;
    size_t jneed = (size_t)points * 10;
    size_t fneed = (size_t)points * 2;
    size_t total = cneed + jneed + fneed;
    if (total > sw_cap) {
        free(sw_buf);
        sw_buf = malloc(sizeof(float) * total);
        sw_cap = sw_buf ? total : 0;
    }
    if (!sw_buf) return;
    float *canvas = sw_buf, *J = canvas + cneed, *f = J + jneed, *f_new = f + points;

    const double TOL = 1e-8;
    const double NEAR = 1e-10;
    for (int i = 0; i < 8; i++) {
        double la = fabs(low[i]), ha = fabs(high[i]);
        double lower = NEAR * (la > 1.0 ? la : 1.0);
        double upper = NEAR * (ha > 1.0 ? ha : 1.0);
        double dl = x[i] - low[i], dh = high[i] - x[i];
        if (dl <= (dh < lower ? dh : lower)) x[i] = low[i] + lower;
        else if (dh <= (dl < upper ? dl : upper)) x[i] = high[i] - upper;
        if (x[i] < low[i] || x[i] > high[i]) x[i] = 0.5 * (low[i] + high[i]);
    }

    double g[8], G[64];
    word_look_work(fields, widths, heights, left, top, count, pad, height, width, scale, window, x,
                   near, want, points, f, NULL, f_scale, g, G, canvas, J, 0);
    double cost = soft_l1_loss(f, points, f_scale);
    word_look_work(fields, widths, heights, left, top, count, pad, height, width, scale, window, x,
                   near, want, points, f, steps, f_scale, g, G, canvas, J, 1);

    int looks = 1, done = 0, has_radius = 0;
    double alpha = 0.0, radius = 1.0;

    while (1) {
        double v[8], dv[8], slope = 0.0;
        for (int i = 0; i < 8; i++) {
            v[i] = 1.0; dv[i] = 0.0;
            if (g[i] < 0.0) { v[i] = high[i] - x[i]; dv[i] = -1.0; }
            else if (g[i] > 0.0) { v[i] = x[i] - low[i]; dv[i] = 1.0; }
            double gv = fabs(g[i] * v[i]);
            if (gv > slope) slope = gv;
            if (dv[i] != 0.0) v[i] /= scale_v[i];
        }
        if (!has_radius) {
            double tmp[8];
            for (int i = 0; i < 8; i++) tmp[i] = x[i] / scale_v[i] / sqrt(v[i]);
            radius = norm8(tmp);
            if (radius == 0.0) radius = 1.0;
            has_radius = 1;
        }
        if (slope < TOL || done || looks >= most) return;

        double d[8], g_h[8], H[64];
        for (int i = 0; i < 8; i++) {
            d[i] = sqrt(v[i]) * scale_v[i];
            g_h[i] = d[i] * g[i];
        }
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) H[i * 8 + j] = G[i * 8 + j] * d[i] * d[j];
            H[i * 8 + i] += g[i] * dv[i] * scale_v[i];
        }
        double evals[8], V[64], s[8], uf[8];
        eigh8_desc(H, evals, V);
        for (int i = 0; i < 8; i++) s[i] = sqrt(evals[i] > 0.0 ? evals[i] : 0.0);
        for (int i = 0; i < 8; i++) {
            double vt = 0.0;
            for (int r = 0; r < 8; r++) vt += V[r * 8 + i] * g_h[r];
            uf[i] = vt / (s[i] > 1e-300 ? s[i] : 1e-300);
        }
        double theta = (1.0 - slope) > 0.995 ? (1.0 - slope) : 0.995;
        double won = -1.0, cost_new = cost;
        double new_x[8];
        while (won <= 0.0 && looks < most) {
            double p_h[8], p[8], step[8], step_h[8];
            alpha = inside_trust8(uf, s, V, points + 8, radius, alpha, p_h);
            for (int i = 0; i < 8; i++) p[i] = d[i] * p_h[i];
            double hoped = choose8(x, H, g_h, p, p_h, d, radius, low, high, theta, step, step_h);
            for (int i = 0; i < 8; i++) {
                double nx = x[i] + step[i];
                if (nx <= low[i]) nx = nextafter(low[i], high[i]);
                else if (nx >= high[i]) nx = nextafter(high[i], low[i]);
                new_x[i] = nx;
            }
            word_look_work(fields, widths, heights, left, top, count, pad, height, width, scale, window, new_x,
                           near, want, points, f_new, NULL, f_scale, g, G, canvas, J, 0);
            looks++;
            double length = norm8(step_h);
            int finite = 1;
            for (int i = 0; i < points; i++) {
                if (!isfinite(f_new[i])) { finite = 0; break; }
            }
            if (!finite) {
                radius = 0.25 * length;
                continue;
            }
            cost_new = soft_l1_loss(f_new, points, f_scale);
            won = cost - cost_new;
            double ratio = hoped > 0.0 ? won / hoped : (hoped == 0.0 && won == 0.0 ? 1.0 : 0.0);
            double wider = ratio < 0.25 ? 0.25 * length
                         : (ratio > 0.75 && length > 0.95 * radius ? 2.0 * radius : radius);
            if ((won < TOL * cost && ratio > 0.25) || norm8(step) < TOL * (TOL + norm8(x))) {
                done = 1;
                break;
            }
            alpha *= radius / wider;
            radius = wider;
        }
        if (won > 0.0) {
            memcpy(x, new_x, sizeof new_x);
            float *tmp = f; f = f_new; f_new = tmp;
            cost = cost_new;
            if (done || looks >= most) return;
            word_look_work(fields, widths, heights, left, top, count, pad, height, width, scale, window, x,
                           near, want, points, f, steps, f_scale, g, G, canvas, J, 1);
        }
    }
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

/* Fused align_clusters inner step:
   resize_area_u8(patch -> (sw, sh)) -> pad(3) -> GaussianBlur(sigma*3) -> TM_CCORR over (2*search+1)^2
   -> quadratic penalty -> argmax (px, py).
   Returns 1 on success, 0 if upsampling fallback needed. */
int align_cluster_shift(const uint8_t *restrict patch, int ph, int pw, int sw, int sh,
                        double sigma3, const float *restrict large, int lw,
                        int roi_y, int roi_x, int search, int *px_out, int *py_out)
{
    if (pw < sw || ph < sh || sw <= 0 || sh <= 0) return 0;
    uint8_t *small = tls_u8((size_t)sh * sw);
    if (!small || !resize_area_u8(patch, ph, pw, small, sh, sw)) return 0;
    int qh = sh + 6, qw = sw + 6;
    size_t qsz = (size_t)qh * qw;
    float *buf = tls_buf(3 * qsz + (size_t)qw + 140);
    if (!buf) return 0;
    float *padded = buf, *q = padded + qsz, *room = q + qsz;
    memset(padded, 0, sizeof(float) * qsz);
    for (int y = 0; y < sh; y++) {
        const uint8_t *srow = small + (size_t)y * sw;
        float *drow = padded + (size_t)(y + 3) * qw + 3;
        for (int x = 0; x < sw; x++) drow[x] = (float)srow[x];
    }
    float k[64];
    int reach;
    gauss_kernel(sigma3, k, &reach);
    blur_with_kernel(padded, q, qw, qh, k, reach, room);

    int side = 2 * search + 1;
    if (side > 31) return 0;
    float corr[31 * 31];
    float cmax = -INFINITY;
    for (int py = 0; py < side; py++) {
        for (int px = 0; px < side; px++) {
            float sum = 0.0f;
            int ry0 = roi_y + py, rx0 = roi_x + px;
            for (int y = 0; y < qh; y++) {
                const float *restrict lr = large + (size_t)(ry0 + y) * lw + rx0;
                const float *restrict qr = q + (size_t)y * qw;
                float rs = 0.0f;
                for (int x = 0; x < qw; x++) rs += lr[x] * qr[x];
                sum += rs;
            }
            corr[py * side + px] = sum;
            if (sum > cmax) cmax = sum;
        }
    }
    float denom = (float)(search > 1 ? search * search : 1);
    float scale = cmax * 0.035f / denom;
    float best = -INFINITY;
    int bx = 0, by = 0;
    for (int py = 0; py < side; py++) {
        int dy = py - search;
        float dy2 = (float)(dy * dy);
        for (int px = 0; px < side; px++) {
            int dx = px - search;
            float v = corr[py * side + px] - scale * (dy2 + (float)(dx * dx));
            if (v > best) {
                best = v;
                bx = px;
                by = py;
            }
        }
    }
    *px_out = bx;
    *py_out = by;
    return 1;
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
