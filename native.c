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
    /* A coarse look finds a good place early. Most others can then be dropped after a few rows. */
    for (int pass = 0; pass < 2; pass++) {
        int step = pass ? 1 : 5;
        for (int y = 0; y < rows; y += step)
            for (int x = 0; x < cols; x += step) {
                if (!allowed[(size_t)y * astride + x])
                    continue;
                size_t at = (size_t)y * stride + x;
                /* Of equal places the first counts. */
                int ties = y < where[0] || (y == where[0] && x < where[1]);
                if (best == 0 && !ties) {
                    if (pass)
                        return best;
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
