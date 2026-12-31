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

/* For a row of places the least which the first image alone can cost there. The squared difference of a part is never
   smaller than that of its mean, and the four quarters of the patch are looked at. */
static void at_least(const double *restrict all, int width, int size, const double *restrict quarter, double share,
                     int y, int cols, float *restrict least)
{
    int h = size / 2;
    const double *restrict a = all + (size_t)y * (width + 1), *restrict b = a + (size_t)h * (width + 1),
                 *restrict c = b + (size_t)h * (width + 1);
    for (int x = 0; x < cols; x++) {
        double p = b[x + h] - b[x] - a[x + h] + a[x] - quarter[0];
        double q = b[x + size] - b[x + h] - a[x + size] + a[x + h] - quarter[1];
        double r = c[x + h] - c[x] - b[x + h] + b[x] - quarter[2];
        double s = c[x + size] - c[x + h] - b[x + size] + b[x + h] - quarter[3];
        /* A little less, because the real sum is rounded. */
        least[x] = (float)((p * p + q * q + r * r + s * s) * share * 0.9995 - 0.01);
    }
}

/* The place in two images where two patches fit best together, by weighted squared difference.
   allowed marks the corners which may be used. first gets the cost of the first image alone. */
static inline __attribute__((always_inline)) double search(const float *restrict im1, const float *restrict t1, const float *restrict w1,
                  const float *restrict im2, const float *restrict t2, const float *restrict w2,
                  int stride, int size, const uint8_t *restrict allowed, int astride, int rows, int cols,
                  int *where, double *first)
{
    float best = INFINITY, one;
    int order[256], n = 0;
    where[0] = where[1] = -1;
    if (size > 256)
        return best;
    /* Rows far apart first, since neighbours say the same. */
    for (int gap = 8; gap; gap /= 2)
        for (int j = gap == 8 ? 0 : gap; j < size; j += gap == 8 ? 8 : 2 * gap)
            order[n++] = j;
    /* Most places can be dropped by their mean alone, if every pixel of the first patch counts the same. */
    double *all = NULL, quarter[4] = {0}, share = 0;
    float *least = NULL;
    int width = cols + size - 1, height = rows + size - 1, same = size % 2 == 0 && w1[0] > 0;
    for (int k = 1; k < size * size && same; k++)
        same = w1[k] == w1[0];
    if (same && (least = malloc(sizeof(float) * cols)) && (all = summed(im1, stride, width, height))) {
        for (int j = 0; j < size; j++)
            for (int i = 0; i < size; i++)
                quarter[2 * (j >= size / 2) + (i >= size / 2)] += t1[j * size + i];
        share = w1[0] / (size / 2 * (size / 2));
    }
    /* A coarse look finds a good place early. Most others can then be dropped after a few rows. */
    for (int pass = 0; pass < 2; pass++) {
        int step = pass ? 1 : 5;
        for (int y = 0; y < rows; y += step) {
            if (all)
                at_least(all, width, size, quarter, share, y, cols, least);
            for (int x = 0; x < cols; x += step) {
                if (!allowed[(size_t)y * astride + x] || (all && least[x] > best))
                    continue;
                size_t at = (size_t)y * stride + x;
                /* Of equal places the first counts. */
                int ties = y < where[0] || (y == where[0] && x < where[1]);
                if (best == 0 && !ties) {
                    if (pass)
                        goto done;
                    continue;
                }
                float sum = misfit(im1 + at, t1, w1, im2 + at, t2, w2, stride, size, order, best, ties, &one);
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
    free(least);
    return best;
}

double best_patch(const float *im1, const float *t1, const float *w1, const float *im2, const float *t2, const float *w2,
                  int stride, int size, const uint8_t *allowed, int astride, int rows, int cols, int *where, double *first)
{
    /* The sizes in use, so that the compiler can unroll their loops. */
    if (size == 16)
        return search(im1, t1, w1, im2, t2, w2, stride, 16, allowed, astride, rows, cols, where, first);
    if (size == 26)
        return search(im1, t1, w1, im2, t2, w2, stride, 26, allowed, astride, rows, cols, where, first);
    return search(im1, t1, w1, im2, t2, w2, stride, size, allowed, astride, rows, cols, where, first);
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
    int tri = n * (n + 1) / 2, count = 6 + 3 * n + tri;
    float *room = aligned_alloc(64, sizeof(float) * (size_t)((w + 16) * 16 + 64));
    size_t step = ((size_t)w + 15) / 16 * 16;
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
    free(room);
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

/* How a blurred word differs from the print at the places near (in the window), for the parameters p: the seven of
   draw_word and the blur. With steps also what the fit needs next: the slopes g and their products G for the soft
   loss of width f_scale, from one small step in each parameter. */
void word_look(const float *const *fields, const int *widths, const int *heights, const double *left, const double *top,
               int count, int pad, int height, int width, int scale, const int *window, const double *p,
               const int *near, const float *want, int points, float *f, const double *steps, double f_scale,
               double *g, double *G)
{
    int h = window[2] - window[0], w = window[3] - window[1];
    size_t size = (size_t)w * h;
    float *canvas = malloc(sizeof(float) * (size * scale * scale + 3 * size + w + 200));
    float *drawn = canvas + size * scale * scale, *soft = drawn + size, *room = soft + size;
    draw_word(fields, widths, heights, left, top, count, p, 0, -1, pad, height, width, scale, window, canvas, drawn);
    if (!steps) {
        blur_small(drawn, soft, w, h, p[7], room);
        for (int i = 0; i < points; i++) f[i] = soft[near[i]] - want[i];
        free(canvas);
        return;
    }
    float *J = malloc(sizeof(float) * points * 10), *one = J + 8 * (size_t)points, *weight = one + points;
    for (int k = 7; k >= 0; k--) {
        double q[8];
        memcpy(q, p, sizeof q);
        q[k] += steps[k];
        if (k < 7)
            draw_word(fields, widths, heights, left, top, count, q, 0, -1, pad, height, width, scale, window, canvas, drawn);
        blur_small(drawn, soft, w, h, q[7], room);
        float *to = J + (size_t)k * points, by = (float)(1 / steps[k]);
        for (int i = 0; i < points; i++) to[i] = (soft[near[i]] - want[i] - f[i]) * by;
    }
    for (int i = 0; i < points; i++) {
        float r = f[i] / (float)f_scale, o = 1 / sqrtf(1 + r * r), v = o - r * r * o * o * o;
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
    free(J);
    free(canvas);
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
