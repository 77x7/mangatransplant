"""Compiled inner loops of native.c. Without a C compiler the callers use their own slower way."""
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

SOURCE = Path(__file__).with_name("native.c")
FLAGS = ["-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-fPIC", "-shared"]


def processor():
    """What the compiler tuned the code for must not be used on another machine."""
    try:
        return next(l for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("flags"))
    except (OSError, StopIteration):
        return ""


@functools.lru_cache(maxsize=1)
def library():
    """The compiled code, or None."""
    if os.environ.get("MT_NATIVE", "1") == "0":
        return None
    key = hashlib.sha256((SOURCE.read_text() + " ".join(FLAGS) + processor()).encode()).hexdigest()[:16]
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mangatransplant" / "native"
    path = folder / f"{key}.so"
    try:
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as work:
                made = Path(work) / "native.so"
                subprocess.run(["cc", *FLAGS, str(SOURCE), "-o", str(made), "-lm"], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
                os.replace(made, path)
        lib = ctypes.CDLL(str(path))
    except (OSError, subprocess.SubprocessError) as e:
        print(f"compiled loops off, everything takes longer: {e}", flush=True)
        return None
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.draw_word.argtypes = [p] * 5 + [i, p, p] + [i] * 5 + [p] * 3
    lib.draw_word.restype = None
    lib.word_look.argtypes = [p] * 5 + [i] * 5 + [p] * 4 + [i, p, p, ctypes.c_double, p, p]
    lib.word_look.restype = None
    lib.word_look_ex.argtypes = [p] * 5 + [i] * 5 + [p] * 4 + [i, p, p, ctypes.c_double, p, p, i]
    lib.word_look_ex.restype = None
    d = ctypes.c_double
    lib.draw_field.argtypes = [p, i, i, p, d, d, d, i, i, i, p, p]
    lib.draw_field.restype = None
    lib.grow_round.argtypes = [p, p, i, i, p, i]
    lib.grow_round.restype = i
    lib.best_patch.argtypes = [p] * 6 + [i, i, p, i, i, i, p, p]
    lib.best_patch.restype = ctypes.c_double
    lib.best_patch_ex.argtypes = [p] * 6 + [i, i, p, i, i, i, p, i, p, p]
    lib.best_patch_ex.restype = ctypes.c_double
    lib.best_patch_ex2.argtypes = [p] * 6 + [i, i, p, i, i, i, p, i, p, i, p, p]
    lib.best_patch_ex2.restype = ctypes.c_double
    lib.thin_along_u8.argtypes = [p, i, i, p, p, p, p, i, i, p]
    lib.thin_along_u8.restype = None
    lib.dilate_ellipse_f32_masked.argtypes = [p, p, i, i, p, i, p]
    lib.dilate_ellipse_f32_masked.restype = None
    lib.best_move.argtypes = [p, p, i, i, i, p, i, p, p]
    lib.best_move.restype = i
    lib.ecc_sums.argtypes = [p, i, i, p, i, i, p, i, p]
    lib.ecc_sums.restype = None
    z = ctypes.c_size_t
    lib.letter_fit.argtypes = [p, p, p, p, i, i, i, i, i, i, p]
    lib.letter_fit.restype = None
    lib.print_tones_medians.argtypes = [p, p, z, i, p]
    lib.print_tones_medians.restype = None
    lib.true_tone_apply.argtypes = [p, p, p, z, i, i, i, p, p]
    lib.true_tone_apply.restype = None
    lib.interp_256.argtypes = [p, z, p, p]
    lib.interp_256.restype = None
    lib.label_max_u8.argtypes = [p, p, z, p]
    lib.label_max_u8.restype = None
    lib.label_counts_u8.argtypes = [p, p, z, i, i, p]
    lib.label_counts_u8.restype = None
    lib.row_line_best.argtypes = [p, p, i, d, d, d, p, p]
    lib.row_line_best.restype = i
    lib.screen_freq_best.argtypes = [p, p, i, d, d, d]
    lib.screen_freq_best.restype = i
    lib.cc_stats_u8.argtypes = [p, i, i, i, i, i, p, p, i]
    lib.cc_stats_u8.restype = i
    lib.compose_tile.argtypes = [p, p, p, p, p, i, i, i, i, p]
    lib.compose_tile.restype = None
    lib.cosine_f32.argtypes = [p, p, z]
    lib.cosine_f32.restype = d
    lib.cosine_f32_norm.argtypes = [p, p, z, ctypes.c_float]
    lib.cosine_f32_norm.restype = d
    lib.cosine_sub_f32_norm.argtypes = [p, i, p, i, i, i, i, i, i, ctypes.c_float]
    lib.cosine_sub_f32_norm.restype = d
    lib.cosine_masked_f32.argtypes = [p, i, p, i, p, i, i]
    lib.cosine_masked_f32.restype = d
    lib.dilate9_bbox_f32.argtypes = [p, i, i, p, p]
    lib.dilate9_bbox_f32.restype = i
    lib.layout_resize_ascii.argtypes = [p] * 10 + [ctypes.c_char_p, i, i, i, d, d, i, i, p]
    lib.layout_resize_ascii.restype = i
    lib.shrink4_u8.argtypes = [p, i, p, i, i, i]
    lib.shrink4_u8.restype = None
    lib.resize_area_u8_pub.argtypes = [p, i, i, p, i, i]
    lib.resize_area_u8_pub.restype = i
    lib.shortlist_ascii.argtypes = [p] * 10 + [ctypes.c_char_p, i, i, i, d, d, i, i, i, d, p, d]
    lib.shortlist_ascii.restype = d
    lib.render_glyphs_u8.argtypes = [p] * 7 + [i] * 5 + [p, i]
    lib.render_glyphs_u8.restype = i
    return lib


def plain(a, kind):
    """The array in one piece and of one kind."""
    return np.ascontiguousarray(a, dtype=kind)


_DRAW_CANVAS = np.empty(0, "f4")
_DRAW_PLACE = np.empty(4, "i4")


class Glyphs:
    """The letters of a word as draw_word needs them: fields of distances and their places."""

    def __init__(self, parts):
        self.parts = parts
        self.fields = [plain(f, "f4") for f, _, _ in parts]
        table = [np.array([f.ctypes.data for f in self.fields], "u8"),
                 np.array([f.shape[1] for f in self.fields], "i4"), np.array([f.shape[0] for f in self.fields], "i4"),
                 np.array([x for _, x, _ in parts], "f8"), np.array([y for _, _, y in parts], "f8")]
        self.table, self.at = table, [t.ctypes.data for t in table]

    def draw(self, p, shape, shifts, scale, only, window, pad):
        global _DRAW_CANVAS
        height, width = shape
        y, x, v, u = window or (0, 0, height, width)
        out = np.empty((v - y, u - x), "f4")
        need = out.size * scale * scale
        if _DRAW_CANVAS.size < need:
            _DRAW_CANVAS = np.empty(need, "f4")
        p = p if (isinstance(p, np.ndarray) and p.dtype == np.float64 and p.flags.c_contiguous) else plain(p, "f8")
        _DRAW_PLACE[0], _DRAW_PLACE[1], _DRAW_PLACE[2], _DRAW_PLACE[3] = y, x, v, u
        shifts = None if shifts is None else plain(shifts, "f8")
        library().draw_word(*self.at, len(self.fields), p.ctypes.data, None if shifts is None else shifts.ctypes.data,
                            -1 if only is None else only, pad, height, width, scale, _DRAW_PLACE.ctypes.data,
                            _DRAW_CANVAS.ctypes.data, out.ctypes.data)
        return out


_LAST_LOOK = (None, None)


class Look:
    """A word against the print, as one step of block_type.refine needs it. Only with the compiled code."""

    def __init__(self, glyphs, shape, scale, window, near, want, pad):
        self.glyphs, self.place = glyphs, np.array(window, "i4")
        self.near, self.want = np.flatnonzero(near).astype("i4"), plain(want, "f4")
        self.head = *glyphs.at, len(glyphs.fields), pad, *shape, scale, self.place.ctypes.data

    def error(self, p):
        global _LAST_LOOK
        p = p if (isinstance(p, np.ndarray) and p.dtype == np.float64 and p.flags.c_contiguous) else plain(p, "f8")
        f = np.empty(len(self.want), "f4")
        library().word_look_ex(*self.head, p.ctypes.data, self.near.ctypes.data, self.want.ctypes.data, len(f),
                               f.ctypes.data, None, 0, None, None, 0)
        _LAST_LOOK = (self, (float(p[0]), float(p[1]), float(p[2]), float(p[3]),
                             float(p[4]), float(p[5]), float(p[6])))
        return f

    def slopes(self, p, f, steps, f_scale):
        """What bounded_fit.solve needs at p, where the error is f: the gradient and the squared Jacobian."""
        global _LAST_LOOK
        p = p if (isinstance(p, np.ndarray) and p.dtype == np.float64 and p.flags.c_contiguous) else plain(p, "f8")
        f = f if (isinstance(f, np.ndarray) and f.dtype == np.float32 and f.flags.c_contiguous) else plain(f, "f4")
        steps = steps if (isinstance(steps, np.ndarray) and steps.dtype == np.float64 and steps.flags.c_contiguous) else plain(steps, "f8")
        g, G = np.empty(8), np.empty((8, 8))
        reuse = 1 if (_LAST_LOOK[0] is self and _LAST_LOOK[1] == (
            float(p[0]), float(p[1]), float(p[2]), float(p[3]),
            float(p[4]), float(p[5]), float(p[6]))) else 0
        _LAST_LOOK = (None, None)
        library().word_look_ex(*self.head, p.ctypes.data, self.near.ctypes.data, self.want.ctypes.data, len(f),
                               f.ctypes.data, steps.ctypes.data, f_scale, g.ctypes.data, G.ctypes.data, reuse)
        return g, G


def draw_field(field, matrix, shape, scale, border, gain, add):
    """Ink of an outline given by its distances, moved by matrix onto a raster scale times finer."""
    global _DRAW_CANVAS
    if not library():
        size = shape[1] * scale, shape[0] * scale
        ink = cv2.warpAffine(field, matrix, size, borderValue=border) * gain + add
        return cv2.resize(np.clip(ink, 0, 1), shape[::-1], interpolation=cv2.INTER_AREA)
    field = field if (isinstance(field, np.ndarray) and field.dtype == np.float32 and field.flags.c_contiguous) else plain(field, "f4")
    matrix = plain(matrix, "f8")
    out = np.empty(shape, "f4")
    need = out.size * scale * scale
    if _DRAW_CANVAS.size < need:
        _DRAW_CANVAS = np.empty(need, "f4")
    library().draw_field(field.ctypes.data, field.shape[1], field.shape[0], matrix.ctypes.data, border, gain, add,
                         *shape, scale, _DRAW_CANVAS.ctypes.data, out.ctypes.data)
    return out


def best_patch(first, second, allowed, *, integral=None):
    """Where a square patch fits best into two images of one size: (row, column, cost, cost in the first), or None.

    first and second hold an image, the patch and the weight of its pixels. allowed marks the corners to try.
    integral, if given, is a float64 integral view matching im1's top-left corner (from cv2.integral(full_page)[a:, b:]).
    """
    im1, t1, w1 = first
    im2, t2, w2 = second
    assert im1.shape == im2.shape and im1.dtype == im2.dtype == np.float32 and im1.strides == im2.strides
    size = len(t1)
    assert allowed.shape[0] + size - 1 <= im1.shape[0] and allowed.shape[1] + size - 1 <= im1.shape[1]
    small = [plain(a, "f4") for a in (t1, w1, t2, w2)]
    allowed = allowed.view("u1")
    where, one = np.zeros(2, "i4"), ctypes.c_double()
    pre1 = pre2 = None
    st1 = st2 = 0
    if isinstance(integral, tuple):
        i1, i2 = integral
        if i1 is not None and i1.dtype == np.float64 and i1.strides[1] == 8:
            pre1, st1 = i1.__array_interface__["data"][0], i1.strides[0] // 8
        if i2 is not None and i2.dtype == np.float64 and i2.strides[1] == 8:
            pre2, st2 = i2.__array_interface__["data"][0], i2.strides[0] // 8
    elif integral is not None and integral.dtype == np.float64 and integral.strides[1] == 8:
        pre1, st1 = integral.__array_interface__["data"][0], integral.strides[0] // 8
    cost = library().best_patch_ex2(
        im1.__array_interface__["data"][0], small[0].__array_interface__["data"][0],
        small[1].__array_interface__["data"][0], im2.__array_interface__["data"][0],
        small[2].__array_interface__["data"][0], small[3].__array_interface__["data"][0],
        im1.strides[0] // 4, size, allowed.__array_interface__["data"][0], allowed.strides[0], *allowed.shape,
        pre1, st1, pre2, st2, where.__array_interface__["data"][0], ctypes.byref(one))
    return None if where[0] < 0 else (int(where[0]), int(where[1]), cost, one.value)


def best_move(page, guide, reach, moves):
    """guide moved place by place, by the first of moves which fits page best, and its mean difference."""
    height, width = page.shape
    padded = np.pad(guide, reach, mode="edge")
    moved, best, moves = np.empty_like(guide), np.empty(page.shape, "u2"), np.array(moves, "i4")
    if not library().best_move(plain(page, "u1").ctypes.data, padded.ctypes.data, width, height, reach,
                               moves.ctypes.data, len(moves), moved.ctypes.data, best.ctypes.data):
        return None
    return moved, best


def grow_round(mask, radius):
    """Dilation by OpenCV's ellipse, which takes OpenCV long for a large one."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    mask, out = plain(mask, "u1"), np.empty(mask.shape, "u1")
    reach = np.array([(int(row.sum()) - 1) // 2 for row in kernel], "i4")
    if radius < 255 and library() and library().grow_round(
            mask.ctypes.data, out.ctypes.data, mask.shape[1], mask.shape[0], reach.ctypes.data, radius):
        return out > 0
    return cv2.dilate(mask, kernel) > 0


def align(want, other, warp, motion, criteria, mask=None, size=5):
    """cv2.findTransformECC, with one look at the pixels for each step instead of many whole pictures.

    Lays other onto want, for a shift, an affine warp or a homography. mask marks what counts of other.
    Returns the correlation and the warp. As there, a cv2.error tells that nothing fits.
    """
    if not library():
        return cv2.findTransformECC(want, other, warp, motion, criteria, mask, size)
    n = {cv2.MOTION_TRANSLATION: 2, cv2.MOTION_AFFINE: 6, cv2.MOTION_HOMOGRAPHY: 8}[motion]
    matrix = np.eye(3)
    matrix[: len(warp)] = warp
    blur = lambda a: cv2.GaussianBlur(a.astype("f4"), (size, size), 0)
    want, other = plain(blur(want), "f4"), blur(other)
    # Beside something which does not count the blurred picture does not either.
    known = np.ones(other.shape, "f4") if mask is None else (blur(mask > 0) > 0.95).astype("f4")
    slope = np.float32([[-0.5, 0, 0.5]])
    cells = plain(cv2.merge([other, cv2.filter2D(other, -1, slope) * known,
                             cv2.filter2D(other, -1, slope.T) * known, known]), "f4")
    sums, upper = np.empty(6 + 3 * n + n * (n + 1) // 2), np.triu_indices(n)
    last, score = -criteria[2], -1.0
    for _ in range(criteria[1]):
        if abs(score - last) < criteria[2]:
            break
        library().ecc_sums(want.ctypes.data, *want.shape, cells.ctypes.data, *other.shape, matrix.ctypes.data, n,
                           sums.ctypes.data)
        count, i, t, ii, tt, it = sums[:6]
        if count <= n:
            raise cv2.error("nothing in common")
        j, ji, jt = sums[6 : 6 + 3 * n].reshape(n, 3).T
        square = np.zeros((n, n))
        square[upper] = sums[6 + 3 * n :]
        square += np.triu(square, 1).T
        spread, common = ii - i * i / count, it - i * t / count
        last, score = score, common / np.sqrt(max(1e-12, spread * (tt - t * t / count)))
        ji, jt = ji - i / count * j, jt - t / count * j
        try:
            found = np.linalg.solve(square, np.stack([ji, jt], 1))
        except np.linalg.LinAlgError:
            raise cv2.error("nothing to hold on to") from None
        less = common - jt @ found[:, 0]
        if not np.isfinite(less) or less <= 0:
            raise cv2.error("no correlation")
        step = (spread - ji @ found[:, 0]) / less * found[:, 1] - found[:, 0]
        if n == 2:
            matrix[:2, 2] += step
        elif n == 6:
            matrix[:2] += step.reshape(3, 2).T
        else:
            matrix += np.append(step, 0).reshape(3, 3).T
    return float(score), matrix[: len(warp)].astype("f4")


def letter_fit(letter, print_, own, other, x, y):
    """Best half-pixel-shifted gap of one letter against the print, matching letter_check.fit."""
    lib = library()
    if not lib:
        return None
    letter, print_, own, other = (plain(a, "f4") for a in (letter, print_, own, other))
    h, w = letter.shape
    ph, pw = print_.shape
    out = np.empty((h, w), "f4")
    lib.letter_fit(letter.ctypes.data, print_.ctypes.data, own.ctypes.data, other.ctypes.data,
                   h, w, ph, pw, int(x), int(y), out.ctypes.data)
    return out


def print_tones_medians(a, b, min_count=400):
    """Binned medians for retype.print_tones, or None if native code is off."""
    lib = library()
    if not lib:
        return None
    a, b = plain(a, "f4"), plain(b, "f4")
    out = np.empty(32, "f8")
    lib.print_tones_medians(a.ctypes.data, b.ctypes.data, a.size, int(min_count), out.ctypes.data)
    return out


def true_tone_apply(wide, printed, calm, step, least, darkest):
    """Single-pass binned tone shift for retype.true_tone, or None if native code is off."""
    lib = library()
    if not lib or (240 // step - darkest // step + 1) > 256:
        return None
    wide, printed, calm = plain(wide, "f4"), plain(printed, "f4"), plain(calm, "u1")
    target = np.empty(wide.shape, "f4")
    known = np.empty(wide.shape, "u1")
    lib.true_tone_apply(wide.ctypes.data, printed.ctypes.data, calm.ctypes.data, wide.size,
                        int(step), int(least), int(darkest), target.ctypes.data, known.ctypes.data)
    return target, known.view(bool)


def interp_256(x, fp):
    """Linear interpolation for xp = 0..255 without binary search."""
    lib = library()
    if not lib or len(fp) != 256:
        return np.interp(x, np.arange(256), fp)
    x_c, fp_c = plain(x, "f4"), plain(fp, "f8")
    out = np.empty(x.shape, "f8")
    lib.interp_256(x_c.ctypes.data, x_c.size, fp_c.ctypes.data, out.ctypes.data)
    return out


def label_max_u8(labels, image, n):
    """Per-label maximum of a uint8 image, replacing np.maximum.at."""
    peak = np.zeros(n, "f4")
    lib = library()
    if not lib:
        np.maximum.at(peak, labels.ravel(), image.ravel())
        return peak
    labels_c, image_c = plain(labels, "i4"), plain(image, "u1")
    lib.label_max_u8(labels_c.ctypes.data, image_c.ctypes.data, labels_c.size, peak.ctypes.data)
    return peak


def label_counts_u8(labels, mask, n, *, invert=False):
    """Exact per-label count matching np.bincount(labels[~mask if invert else mask], minlength=n)."""
    lib = library()
    if not lib or labels.dtype != np.int32:
        m = ~mask if invert else mask
        return np.bincount(labels[m], minlength=n)
    lc = labels if labels.flags.c_contiguous else np.ascontiguousarray(labels, dtype="i4")
    mc = mask.view("u1") if mask.dtype == np.bool_ else mask
    mc = mc if mc.flags.c_contiguous else np.ascontiguousarray(mc, dtype="u1")
    out = np.empty(n, "i8")
    lib.label_counts_u8(lc.__array_interface__["data"][0], mc.__array_interface__["data"][0],
                        lc.size, int(n), 1 if invert else 0, out.__array_interface__["data"][0])
    return out


def row_line_best(xs, ys, min_dx, max_slope, tol):
    """Exact pair search for transplant.row_line: (count, i, j) or None."""
    lib = library()
    if not lib:
        return None
    xc, yc = plain(xs, "f8"), plain(ys, "f8")
    oi, oj = ctypes.c_int(), ctypes.c_int()
    cnt = lib.row_line_best(xc.ctypes.data, yc.ctypes.data, len(xc),
                            float(min_dx), float(max_slope), float(tol),
                            ctypes.byref(oi), ctypes.byref(oj))
    return None if cnt < 0 else (int(cnt), int(oi.value), int(oj.value))


def screen_freq_best(pos, residual, fy, fx, step):
    """Exact 3x3 argmax index in [0..8] for transplant._screen_frequencies, or None."""
    lib = library()
    if not lib:
        return None
    pc, rc = plain(pos, "f8"), plain(residual, "f4")
    return int(lib.screen_freq_best(pc.ctypes.data, rc.ctypes.data, len(rc),
                                    float(fy), float(fx), float(step)))


_CC_STATS = np.empty((4096, 5), "i4")


def cc_stats_u8(img, thresh=1, *, invert=False, connectivity=8):
    """Exact cv2.connectedComponentsWithStats on (img < thresh if invert else img >= thresh), skipping centroids."""
    lib = library()
    if lib and img.ndim == 2 and (img.dtype == np.uint8 or img.dtype == np.bool_):
        ic = img.view("u1") if img.dtype == np.bool_ else img
        if not ic.flags.c_contiguous:
            ic = np.ascontiguousarray(ic, dtype="u1")
        h, w = ic.shape
        if h > 0 and w > 0:
            labels = np.empty((h, w), "i4")
            inv = 1 if invert else 0
            conn = int(connectivity)
            n = lib.cc_stats_u8(ic.__array_interface__["data"][0], h, w, int(thresh), inv, conn,
                                labels.__array_interface__["data"][0],
                                _CC_STATS.__array_interface__["data"][0], len(_CC_STATS))
            if n >= 0:
                return n, labels, _CC_STATS[:n].copy()
            max_l = min(h * w + 2, max(len(_CC_STATS) * 2, (h * w) // 4 + 16))
            stats = np.empty((max_l, 5), "i4")
            n = lib.cc_stats_u8(ic.__array_interface__["data"][0], h, w, int(thresh), inv, conn,
                                labels.__array_interface__["data"][0],
                                stats.__array_interface__["data"][0], max_l)
            if n >= 0:
                return n, labels, stats[:n].copy()
    m = (img < thresh) if invert else (img >= thresh)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype("uint8"), connectivity=connectivity)
    return n, labels, stats


def cosine_sub_f32(sub, target, by0, by1, bx0, bx1, target_norm):
    """Bit-identical cosine_f32 when the first array is zero outside [by0:by1, bx0:bx1]."""
    lib = library()
    sc = sub if sub.strides[1] == 4 else np.ascontiguousarray(sub, dtype="f4")
    tc = target if target.flags.c_contiguous else np.ascontiguousarray(target, dtype="f4")
    H, W = tc.shape
    return lib.cosine_sub_f32_norm(
        sc.__array_interface__["data"][0], sc.strides[0] // 4,
        tc.__array_interface__["data"][0], H, W,
        int(by0), int(by1), int(bx0), int(bx1), float(target_norm),
    )


_CT_CAP = 64
_CT_PTRS = (ctypes.c_uint64 * _CT_CAP)()
_CT_WS = (ctypes.c_int32 * _CT_CAP)()
_CT_HS = (ctypes.c_int32 * _CT_CAP)()
_CT_XS = (ctypes.c_int32 * _CT_CAP)()
_CT_YS = (ctypes.c_int32 * _CT_CAP)()


def compose_tile(chunks, tile_w, tile_h, mode=0):
    """Composite (array, x, y) uint8 glyphs into a tight (tile_h, tile_w) array."""
    global _CT_CAP, _CT_PTRS, _CT_WS, _CT_HS, _CT_XS, _CT_YS
    out = np.empty((tile_h, tile_w), "u1")
    lib = library()
    n = len(chunks)
    if not lib or not n:
        out.fill(0)
        for a, x, y in chunks:
            ah, aw = a.shape
            r0, r1 = max(0, -y), min(ah, tile_h - y)
            c0, c1 = max(0, -x), min(aw, tile_w - x)
            if r1 <= r0 or c1 <= c0:
                continue
            src = a[r0:r1, c0:c1]
            dst = out[y + r0 : y + r1, x + c0 : x + c1]
            if mode == 0:
                np.maximum(dst, src, out=dst)
            else:
                d, aa = dst.astype(np.int32), src.astype(np.int32)
                t = d * aa + 128
                dst[:] = (d + aa - ((t + (t >> 8)) >> 8)).astype(np.uint8)
        return out
    if n > _CT_CAP:
        _CT_CAP = max(n, _CT_CAP * 2)
        _CT_PTRS = (ctypes.c_uint64 * _CT_CAP)()
        _CT_WS = (ctypes.c_int32 * _CT_CAP)()
        _CT_HS = (ctypes.c_int32 * _CT_CAP)()
        _CT_XS = (ctypes.c_int32 * _CT_CAP)()
        _CT_YS = (ctypes.c_int32 * _CT_CAP)()
    keep = None
    for idx, (a, x, y) in enumerate(chunks):
        if a.dtype != np.uint8 or not a.flags.c_contiguous:
            a = np.ascontiguousarray(a, dtype="u1")
            if keep is None:
                keep = [a]
            else:
                keep.append(a)
        _CT_PTRS[idx] = a.__array_interface__["data"][0]
        _CT_HS[idx], _CT_WS[idx] = a.shape
        _CT_XS[idx] = x
        _CT_YS[idx] = y
    lib.compose_tile(_CT_PTRS, _CT_WS, _CT_HS, _CT_XS, _CT_YS,
                     n, int(tile_w), int(tile_h), int(mode), out.__array_interface__["data"][0])
    return out


def shortlist_ascii(table_ptrs, text_bytes, bw, bh, lo, hi, dst_w, dst_h, fixed5, sigma, ref, ref_norm):
    """Fused ASCII layout + aspect check + resize + exact blur + exact cosine in C."""
    lib = library()
    if not lib:
        return -2.0
    rc = plain(ref, "f4")
    if fixed5:
        return lib.shortlist_ascii(*table_ptrs, text_bytes, len(text_bytes),
                                   int(bw), int(bh), float(lo), float(hi),
                                   int(dst_w), int(dst_h), 1, float(sigma),
                                   rc.__array_interface__["data"][0], float(ref_norm))
    stamp = np.empty((dst_h, dst_w), "u1")
    st = lib.layout_resize_ascii(*table_ptrs, text_bytes, len(text_bytes),
                                 int(bw), int(bh), float(lo), float(hi),
                                 int(dst_w), int(dst_h), stamp.__array_interface__["data"][0])
    if st == 0:
        return -1.0
    if st < 0:
        return -2.0
    blurred = cv2.GaussianBlur(stamp.astype("f4"), (0, 0), float(sigma))
    return lib.cosine_f32_norm(blurred.__array_interface__["data"][0],
                               rc.__array_interface__["data"][0], blurred.size, float(ref_norm))


def resize_area_u8(src, dst_w, dst_h):
    """Exact OpenCV cv2.resize(src, (dst_w, dst_h), INTER_AREA) for uint8 downsampling."""
    lib = library()
    if lib and src.dtype == np.uint8 and src.shape[1] >= dst_w and src.shape[0] >= dst_h:
        sc = src if src.flags.c_contiguous else np.ascontiguousarray(src, dtype="u1")
        out = np.empty((dst_h, dst_w), "u1")
        if lib.resize_area_u8_pub(sc.__array_interface__["data"][0], sc.shape[0], sc.shape[1],
                                  out.__array_interface__["data"][0], dst_h, dst_w):
            return out
    return cv2.resize(src, (dst_w, dst_h), interpolation=cv2.INTER_AREA)


def score_tile_box(tile, x, y, w, h, sigma, target, target_norm, tmp=None):
    """Exact INTER_AREA resize + placement + 8-aligned tight cv2.GaussianBlur + exact cosine."""
    lib = library()
    H, W = target.shape
    if lib and target.dtype == np.float32:
        reach = (int(round(max(0.3, float(sigma)) * 8 + 1)) | 1) // 2
        py0, py1 = max(0, y - 2 * reach), min(H, y + h + 2 * reach)
        px0, px1 = max(0, (x - 2 * reach) & ~7), min(W, x + w + 2 * reach + 8)
        if (py1 - py0) * (px1 - px0) < H * W:
            sub = np.zeros((py1 - py0, px1 - px0), "f4")
            sub[y - py0 : y - py0 + h, x - px0 : x - px0 + w] = resize_area_u8(tile, w, h)
            sub = cv2.GaussianBlur(sub, (0, 0), sigma)
            by0, by1 = max(0, y - reach), min(H, y + h + reach)
            bx0, bx1 = max(0, x - reach), min(W, x + w + reach)
            return cosine_sub_f32(sub[by0 - py0 : by1 - py0, bx0 - px0 : bx1 - px0],
                                  target, by0, by1, bx0, bx1, target_norm)
    if tmp is None:
        tmp = np.zeros(target.shape, "u1")
    tmp[y : y + h, x : x + w] = resize_area_u8(tile, w, h)
    return blur_cosine_u8(tmp, sigma, target, target_norm)


_DIL9_BBOX = np.empty(4, "i4")
_DIL9_MASK = np.empty(0, "u1")


def agreement_f32(cover, target, sigma):
    """Bit-identical block_type.agreement(cover, target, sigma) via tight 8-aligned OpenCV blur + exact C cosine."""
    global _DIL9_MASK
    lib = library()
    if not lib or cover.dtype != np.float32 or target.dtype != np.float32:
        return None
    cc = cover if cover.flags.c_contiguous else np.ascontiguousarray(cover, dtype="f4")
    tc = target if target.flags.c_contiguous else np.ascontiguousarray(target, dtype="f4")
    h, w = cc.shape
    need = h * w
    if _DIL9_MASK.size < need:
        _DIL9_MASK = np.empty(need, "u1")
    if not lib.dilate9_bbox_f32(cc.__array_interface__["data"][0], h, w,
                                _DIL9_BBOX.ctypes.data, _DIL9_MASK.__array_interface__["data"][0]):
        return 0.0
    dy0, dy1, dx0, dx1 = int(_DIL9_BBOX[0]), int(_DIL9_BBOX[1]), int(_DIL9_BBOX[2]), int(_DIL9_BBOX[3])
    sig = max(0.3, float(sigma))
    reach = (int(round(sig * 8 + 1)) | 1) // 2
    by0 = max(0, dy0 - reach)
    by1 = min(h, dy1 + reach)
    bx0 = max(0, (dx0 - reach) & ~7)
    bx1 = min(w, dx1 + reach + 8)
    sub = cv2.GaussianBlur(cc[by0:by1, bx0:bx1], (0, 0), sig)
    sub_view = sub[dy0 - by0 : dy1 - by0, dx0 - bx0 : dx1 - bx0]
    trg_view = tc[dy0:dy1, dx0:dx1]
    return lib.cosine_masked_f32(
        sub_view.__array_interface__["data"][0], sub_view.strides[0] // 4,
        trg_view.__array_interface__["data"][0], trg_view.strides[0] // 4,
        _DIL9_MASK.__array_interface__["data"][0], dy1 - dy0, dx1 - dx0,
    )


def thin_along_u8(depth, dy, dx, wt, starts, min_out=0):
    """Sparse multi-kernel max filter2D on uint8, replacing 12 dense 11x11 filter2D calls."""
    lib = library()
    if not lib:
        return None
    dc = plain(depth, "u1")
    out = np.empty_like(dc)
    lib.thin_along_u8(dc.__array_interface__["data"][0], dc.shape[0], dc.shape[1],
                      dy.ctypes.data, dx.ctypes.data, wt.ctypes.data, starts.ctypes.data,
                      len(starts) - 1, int(min_out), out.__array_interface__["data"][0])
    return out


def dilate_ellipse_f32_masked(src, mask, radius):
    """Exact cv2.dilate(src, MORPH_ELLIPSE(2*r+1)) evaluated only where mask is True."""
    lib = library()
    if not lib:
        return cv2.dilate(src, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    reach = np.array([(int(row.sum()) - 1) // 2 for row in kernel], "i4")
    sc, mc = plain(src, "f4"), plain(mask, "u1")
    out = np.empty(sc.shape, "f4")
    lib.dilate_ellipse_f32_masked(sc.__array_interface__["data"][0], mc.__array_interface__["data"][0],
                                  sc.shape[0], sc.shape[1], reach.ctypes.data, int(radius),
                                  out.__array_interface__["data"][0])
    return out


def cosine_f32(a, b, bb=None):
    """Bit-identical vector_type.cosine(a, b) for float32 arrays (NumPy pairwise sum + float32 division)."""
    lib = library()
    if not lib or a.dtype != np.float32 or b.dtype != np.float32:
        denom = max(1.0, float(np.sqrt(np.sum(a * a) * (np.sum(b * b) if bb is None else np.float32(bb)))))
        return float(np.sum(a * b) / denom)
    ac = a if a.flags.c_contiguous else np.ascontiguousarray(a, dtype="f4")
    bc = b if b.flags.c_contiguous else np.ascontiguousarray(b, dtype="f4")
    if bb is None:
        return lib.cosine_f32(ac.__array_interface__["data"][0], bc.__array_interface__["data"][0], ac.size)
    return lib.cosine_f32_norm(ac.__array_interface__["data"][0], bc.__array_interface__["data"][0], ac.size, float(bb))


def blur_cosine_u8(mask, sigma, target, target_norm):
    """Bit-identical cosine(cv2.GaussianBlur(mask.astype(f32), (0, 0), sigma), target)."""
    return cosine_f32(cv2.GaussianBlur(mask.astype("f4"), (0, 0), sigma), target, target_norm)


def scan_score_u8(mask, sigmas, target, target_norm):
    """Bit-identical max((blur_cosine_u8(mask, s, target, target_norm), s) for s in sigmas)."""
    pixels = mask.astype("f4")
    return max((cosine_f32(cv2.GaussianBlur(pixels, (0, 0), s), target, target_norm), s) for s in sigmas)


def fit_box(tile, target, sigma, target_norm, params):
    """Disabled: cv2.GaussianBlur float32 differs by 1 ULP from C blur, so use exact OpenCV path."""
    return None


def shrink4_u8(canvas, out):
    """Exact 4x4 INTER_AREA uint8 downsampling into out."""
    lib = library()
    h, w = out.shape
    if not lib:
        out[:] = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
        return
    cc = plain(canvas, "u1")
    assert out.flags.c_contiguous or out.strides[1] == 1
    lib.shrink4_u8(cc.ctypes.data, cc.strides[0], out.ctypes.data, out.strides[0], w, h)


_RG_CAP = 64
_RG_PTRS = (ctypes.c_uint64 * _RG_CAP)()
_RG_SWS = (ctypes.c_int32 * _RG_CAP)()
_RG_SHS = (ctypes.c_int32 * _RG_CAP)()
_RG_IXS = (ctypes.c_int32 * _RG_CAP)()
_RG_IYS = (ctypes.c_int32 * _RG_CAP)()
_RG_IWS = (ctypes.c_int32 * _RG_CAP)()
_RG_IHS = (ctypes.c_int32 * _RG_CAP)()


def render_glyphs_u8(placed, x0, y0, cw, ch, out_view):
    """Fused INTER_AREA glyph resize + max composite + 4x shrink directly into out_view."""
    global _RG_CAP, _RG_PTRS, _RG_SWS, _RG_SHS, _RG_IXS, _RG_IYS, _RG_IWS, _RG_IHS
    lib = library()
    n = len(placed)
    if not lib or not n:
        return False
    if n > _RG_CAP:
        _RG_CAP = max(n, _RG_CAP * 2)
        _RG_PTRS = (ctypes.c_uint64 * _RG_CAP)()
        _RG_SWS = (ctypes.c_int32 * _RG_CAP)()
        _RG_SHS = (ctypes.c_int32 * _RG_CAP)()
        _RG_IXS = (ctypes.c_int32 * _RG_CAP)()
        _RG_IYS = (ctypes.c_int32 * _RG_CAP)()
        _RG_IWS = (ctypes.c_int32 * _RG_CAP)()
        _RG_IHS = (ctypes.c_int32 * _RG_CAP)()
    keep = None
    for idx, (a, ix, iy, iw, ih) in enumerate(placed):
        if a.dtype != np.uint8 or not a.flags.c_contiguous:
            a = np.ascontiguousarray(a, dtype="u1")
            if keep is None:
                keep = [a]
            else:
                keep.append(a)
        _RG_PTRS[idx] = a.__array_interface__["data"][0]
        _RG_SHS[idx], _RG_SWS[idx] = a.shape
        _RG_IXS[idx], _RG_IYS[idx] = ix, iy
        _RG_IWS[idx], _RG_IHS[idx] = iw, ih
    return bool(lib.render_glyphs_u8(
        _RG_PTRS, _RG_SWS, _RG_SHS, _RG_IXS, _RG_IYS, _RG_IWS, _RG_IHS, n,
        int(x0), int(y0), int(cw), int(ch), out_view.ctypes.data, out_view.strides[0],
    ))
