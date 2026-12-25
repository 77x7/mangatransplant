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
    d = ctypes.c_double
    lib.draw_field.argtypes = [p, i, i, p, d, d, d, i, i, i, p, p]
    lib.draw_field.restype = None
    lib.grow_round.argtypes = [p, p, i, i, p, i]
    lib.grow_round.restype = i
    lib.best_patch.argtypes = [p] * 6 + [i, i, p, i, i, i, p, p]
    lib.best_patch.restype = ctypes.c_double
    lib.best_move.argtypes = [p, p, i, i, i, p, i, p, p]
    lib.best_move.restype = i
    return lib


def plain(a, kind):
    """The array in one piece and of one kind."""
    return np.ascontiguousarray(a, dtype=kind)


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
        height, width = shape
        y, x, v, u = window or (0, 0, height, width)
        out = np.empty((v - y, u - x), "f4")
        canvas = np.empty(out.size * scale * scale, "f4")
        p, place = plain(p, "f8"), np.array([y, x, v, u], "i4")
        shifts = None if shifts is None else plain(shifts, "f8")
        library().draw_word(*self.at, len(self.fields), p.ctypes.data, None if shifts is None else shifts.ctypes.data,
                            -1 if only is None else only, pad, height, width, scale, place.ctypes.data,
                            canvas.ctypes.data, out.ctypes.data)
        return out


def draw_field(field, matrix, shape, scale, border, gain, add):
    """Ink of an outline given by its distances, moved by matrix onto a raster scale times finer."""
    if not library():
        size = shape[1] * scale, shape[0] * scale
        ink = cv2.warpAffine(field, matrix, size, borderValue=border) * gain + add
        return cv2.resize(np.clip(ink, 0, 1), shape[::-1], interpolation=cv2.INTER_AREA)
    field, matrix = plain(field, "f4"), plain(matrix, "f8")
    out = np.empty(shape, "f4")
    canvas = np.empty(out.size * scale * scale, "f4")
    library().draw_field(field.ctypes.data, field.shape[1], field.shape[0], matrix.ctypes.data, border, gain, add,
                         *shape, scale, canvas.ctypes.data, out.ctypes.data)
    return out


def best_patch(first, second, allowed):
    """Where a square patch fits best into two images of one size: (row, column, cost, cost in the first), or None.

    first and second hold an image, the patch and the weight of its pixels. allowed marks the corners to try.
    """
    im1, t1, w1 = first
    im2, t2, w2 = second
    assert im1.shape == im2.shape and im1.dtype == im2.dtype == np.float32 and im1.strides == im2.strides
    size = len(t1)
    assert allowed.shape[0] + size - 1 <= im1.shape[0] and allowed.shape[1] + size - 1 <= im1.shape[1]
    small = [plain(a, "f4") for a in (t1, w1, t2, w2)]
    allowed = allowed.view("u1")
    where, one = np.zeros(2, "i4"), ctypes.c_double()
    cost = library().best_patch(
        im1.ctypes.data, small[0].ctypes.data, small[1].ctypes.data, im2.ctypes.data, small[2].ctypes.data,
        small[3].ctypes.data, im1.strides[0] // 4, size, allowed.ctypes.data, allowed.strides[0], *allowed.shape,
        where.ctypes.data, ctypes.byref(one))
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
