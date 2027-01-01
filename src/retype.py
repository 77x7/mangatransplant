"""Replace scanned English lettering on finished pages with real type.

For chapters whose art is already sharp, such as pages built from an Indonesian print.
Without --source only the lines which are typeset change. With it, art which was filled in
under removed foreign lettering is rebuilt first. Everything else keeps its exact bytes.
"""

import argparse
import difflib
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import weakref
import zipfile
from pathlib import Path

import cv2
import numpy as np

import closing
import english_print
import final_check
import label_type
import margin_repair
import native
from page_workers import Ahead, claimed, share_pages, tidy, turns
import other_editions
import second_reader
import screen_run
import transplant
import visual_qa as qa

IMAGES = (".png", ".jpg", ".jpeg", ".webp")


def load(folder_or_zip):
    """(name, encoded bytes) of every page in reading order."""
    path = Path(folder_or_zip)
    if path.is_dir():
        # A render keeps its held pages in a folder of their own, and may have a copy of them in their place.
        files = {p.name: p for p in [*path.glob("held/*"), *path.iterdir()] if p.suffix.lower() in IMAGES}
        files = [files[name] for name in sorted(files)]
        return [(p.name, p.read_bytes()) for p in files]
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(IMAGES))
        return [(n, z.read(n)) for n in names]


def decode(data, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.frombuffer(data, "uint8"), flag)


_THUMB_CACHE = {}


def thumb(gray, size=(96, 140)):
    key = (id(gray), gray.shape, size)
    hit = _THUMB_CACHE.get(key)
    if hit is not None and hit[0]() is gray:
        return hit[1]
    a = cv2.GaussianBlur(cv2.resize(gray, size, interpolation=cv2.INTER_AREA), (0, 0), 1).astype("f")
    res = a - a.mean()
    if len(_THUMB_CACHE) >= 64:
        _THUMB_CACHE.clear()
    _THUMB_CACHE[key] = (weakref.ref(gray), res)  # Not the page itself, which takes megabytes.
    return res


def alike(a, b):
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-3))


def shifted(a, b, reach=8):
    """Best agreement of two thumbs over small moves, and the move of b against a."""
    height, width = a.shape
    best = (alike(a, b), 0, 0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach // 2, reach // 2 + 1):
            p = a[max(0, -dy) : height - max(0, dy), max(0, -dx) : width - max(0, dx)]
            q = b[max(0, dy) : height - max(0, -dy), max(0, dx) : width - max(0, -dx)]
            best = max(best, (alike(p - p.mean(), q - q.mean()), dx, dy))
    return best


def partner(page, english):
    """Indices of the English page, or right and left half of a spread, showing this page."""
    height, width = page.shape
    best = (0.0, ())
    if width < 1.1 * height:
        choices = [(i,) for i in range(len(english))]
    else:
        choices = [(i,) for i, e in enumerate(english) if e.shape[1] > 1.1 * e.shape[0]]
        choices += [(i, i + 1) for i in range(len(english) - 1)
                    if english[i].shape == english[i + 1].shape]
    mine = thumb(page)
    for choice in choices:
        # Japanese order: the first of two pages is on the right.
        joined = np.hstack([english[i] for i in reversed(choice)])
        best = max(best, (alike(mine, thumb(joined)), choice))
    if best[0] < 0.6:
        # One edition can be cropped higher or lower. Demand more of a match found by moving.
        moved = max(((shifted(mine, thumb(np.hstack([english[i] for i in reversed(c)])))[0], c) for c in choices),
                    default=best)
        if moved[0] > 0.8:
            return moved
    return best if best[0] > 0.6 else (best[0], ())


def sharpened_scan(ref):
    import page_audit

    return np.rint(page_audit.sharpened(ref, ref, ref < 0)).clip(0, 255).astype("uint8")


def register(page, guide):
    """Warp English onto the page. Returns the warped scan, the matrix and the match."""
    height, width = page.shape
    key = transplant._align_key("retype_reg", page.shape, guide.shape,
                                hashlib.sha1(np.ascontiguousarray(page).tobytes()).hexdigest(),
                                hashlib.sha1(np.ascontiguousarray(guide).tobytes()).hexdigest())
    hit = transplant._align_get(key)
    if hit is not None:
        if hit.get("none"):
            return None, None, 0.0
        warp = np.float32(hit["warp"])
        ref = cv2.warpAffine(guide, warp, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
        return ref, warp, float(hit["match"])
    scale = np.float32([[guide.shape[1] / width, 0, 0], [0, guide.shape[0] / height, 0]])
    small = 0.5
    size = (round(width * small), round(height * small))
    a = cv2.GaussianBlur(cv2.resize(page, size, interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype("f")
    b = cv2.GaussianBlur(cv2.resize(guide, size, interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype("f")
    starts = [(0, 0)]
    one, two = thumb(page), thumb(guide)
    if alike(one, two) < 0.8 and any(far := shifted(one, two)[1:]):
        starts.append((far[0] * size[0] / one.shape[1], far[1] * size[1] / one.shape[0]))
    match, move = 0.0, None
    for dx, dy in starts:
        try:
            found = native.align(a, b, np.float32([[1, 0, dx], [0, 1, dy]]), cv2.MOTION_AFFINE,
                                         (3, 80, 1e-7), None, 5)
        except cv2.error:
            continue
        if found[0] > match:
            match, move = found
    if move is None:
        transplant._align_put(key, {"none": True})
        return None, None, 0.0
    move[:, 2] /= small
    full = np.vstack([scale, [0, 0, 1]]) @ np.vstack([move, [0, 0, 1]])
    warp = full[:2].astype("f")
    transplant._align_put(key, {"warp": warp.tolist(), "match": float(match)})
    ref = cv2.warpAffine(guide, warp, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return ref, warp, float(match)


def nearest_line(lines, line, part):
    """Pixels of a crop which belong to this line. The boxes of slanted lines overlap."""
    rows, cols = part
    shape = rows.stop - rows.start, cols.stop - cols.start

    def distance(box, poly):
        paper = np.ones(shape, "uint8")
        points = np.asarray(poly, "f") + (box[0] - cols.start, box[1] - rows.start)
        cv2.fillPoly(paper, [np.rint(points).astype("int32")], 0)
        return cv2.distanceTransform(paper, cv2.DIST_L2, 5) if not paper.all() else np.full(shape, 1e6, "f")

    _, box, poly = line
    mine = np.ones(shape, bool)
    if poly is None:
        return mine
    own = distance(box, poly)
    for _, other, points, _ in lines:
        if other is box or points is None or (other[0] >= cols.stop or other[2] <= cols.start
                                              or other[1] >= rows.stop or other[3] <= rows.start):
            continue
        mine &= own <= distance(other, points)
    return mine


def settle(ref, page, lines, enlarged=None):
    """Move each printed line of the guide onto the same line of the page.

    The lettering was pasted with local corrections, so one page transform is not exact. The enlarged scan moves
    with the guide. Otherwise a soft line would be sharpened with letters which stand beside its own.
    """
    guide, kept, sharp = ref.copy(), [], None if enlarged is None else enlarged.copy()
    m = 7
    # Lettering may touch the edge of the page.
    padded = cv2.copyMakeBorder(page, m, m, m, m, cv2.BORDER_REPLICATE)
    height, width = page.shape
    for text, box, poly, tall in lines:
        x, y, u, v = box
        want = cv2.GaussianBlur(ref[y:v, x:u], (0, 0), 1).astype("f")
        field = cv2.GaussianBlur(padded[y : v + 2 * m, x : u + 2 * m], (0, 0), 1).astype("f")
        score = cv2.matchTemplate(field, want, cv2.TM_CCOEFF_NORMED)
        _, best, _, (dx, dy) = cv2.minMaxLoc(score)
        if best > 0.8 and (dx != m or dy != m) and best > score[m, m] + 0.01:
            i, j = dx - m, dy - m
            left, top, right, bottom = max(0, x + i), max(0, y + j), min(width, u + i), min(height, v + j)
            part = np.s_[top - j : bottom - j, left - i : right - i]
            mine = nearest_line(lines, (text, box, poly), part)
            guide[top:bottom, left:right][mine] = ref[part][mine]
            if sharp is not None:
                sharp[top:bottom, left:right][mine] = enlarged[part][mine]
            box = (left, top, right, bottom)
            if (left, top) != (x + i, y + j):
                poly = np.asarray(poly) + np.array([x + i - left, y + j - top])
        kept.append((text, box, poly, tall, float(best)))
    return guide, kept, sharp


def standing(ref, page, line):
    """Whether the letters of an English line are on the page, or None if the scan has no separate ones.

    Drawing which runs through the box looks the same in both, so only the letters count.
    """
    x, y, u, v = (max(0, int(c)) for c in line[1])
    guide, here = ref[y:v, x:u], page[y:v, x:u]
    if on_black(ref, line):
        guide, here = 255 - guide, 255 - here
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 110).astype("uint8"))
    left, top, w, h, size = stats.T
    letter = (size > 12) & (h > 0.35 * line[3]) & (left > 0) & (top > 0) & (
        left + w < guide.shape[1]) & (top + h < guide.shape[0])
    letter[0] = False
    ink = letter[labels]
    if letter.sum() < 2:
        return None
    dark = cv2.dilate((here < 128).astype("uint8"), np.ones((5, 5), "uint8")) > 0
    return float(dark[ink].mean()) > 0.4


def without_specks(letters, ref, lines):
    """Drop specks of the drawing which pass for a stray dot. Real marks stand in clean white."""
    limit = max((h for *_, h in lines), default=0) ** 2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(letters.astype("uint8"))
    white = np.bincount(labels[ref > 200], minlength=n) / stats[:, 4]
    keep = (stats[:, 4] >= 0.5 * limit) | (white > 0.3)
    keep[0] = False
    return keep[labels]


def spoiled(page, ref):
    """Fill which shows neither the lettering nor the drawing that English has there."""
    kernel = np.ones((7, 7), "uint8")
    p, g = (cv2.GaussianBlur(i, (0, 0), 1) for i in (page, ref))
    # Pasted lettering may stand a few pixels beside the guide.
    off = (p.astype(int) < cv2.erode(g, kernel).astype(int) - 45) | (
        p.astype(int) > cv2.dilate(g, kernel).astype(int) + 45)
    # A flat grey where English has strokes is a failed fill as well.
    raw = page.astype("f")
    spread = np.sqrt(np.maximum(0, cv2.blur(raw * raw, (5, 5)) - cv2.blur(raw, (5, 5)) ** 2))
    strokes = cv2.dilate(ref, kernel).astype(int) - cv2.erode(ref, kernel)
    off |= (page > 60) & (page < 200) & (spread < 40) & (strokes > 70)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(off.astype("uint8"))
    keep = stats[:, 4] >= 60
    keep[0] = False
    return qa.grow(keep[labels], 6)


def beside(source, ref, reach=2):
    """The guide moved onto the source, place by place.

    Redrawn balloons and pasted art stand a pixel or two off between the editions.
    """
    soft = cv2.GaussianBlur(source, (0, 0), 1)
    order = sorted(np.ndindex(2 * reach + 1, 2 * reach + 1), key=lambda o: abs(o[0] - reach) + abs(o[1] - reach))
    if native.library() and (found := native.best_move(soft, ref, reach, order)):
        return np.where(found[1] < 25 * 15 * 15, found[0], ref)
    padded = cv2.copyMakeBorder(ref, reach, reach, reach, reach, cv2.BORDER_REPLICATE)
    height, width = ref.shape
    best, moved = None, None
    for i, j in order:
        guide = padded[i : i + height, j : j + width]
        # Foreign lettering differs everywhere. It must not decide the move.
        cost = cv2.blur(np.minimum(cv2.absdiff(soft, guide), 120).astype("f"), (15, 15))
        if best is None:
            best, moved = cost, guide.copy()
            continue
        better = cost < best - 0.5
        best[better], moved[better] = cost[better], guide[better]
    # Print which shows something else gives no position.
    return np.where(best < 25, moved, ref)


def foreign_strokes(source, guide):
    """Strokes of the source which reach over what English shows as paper.

    Where such a stroke lies on a dark English one, both look the same by chance.
    """
    s, g = source.astype(int), guide.astype(int)
    kernel = np.ones((3, 3), "uint8")
    seeds = cv2.morphologyEx(((g - s > 90) & (s < 150)).astype("uint8"), cv2.MORPH_OPEN, kernel)
    dark = (source < 150).astype("uint8")
    for _ in range(12):
        seeds = cv2.dilate(seeds, kernel) & dark
    return seeds > 0


def empty_tone(source, guide):
    """White of the source, such as the rim of foreign letters, where English shows even tone."""
    # Wider than the gaps between the dots of a screen.
    kernel = np.ones((5, 5), "uint8")
    blank = cv2.erode(source, kernel, borderType=cv2.BORDER_REPLICATE) > 235
    tone = cv2.dilate(guide, kernel, borderType=cv2.BORDER_REPLICATE) < 243
    # A soft dot or stroke on paper is no screen.
    tone = cv2.morphologyEx(tone.astype("uint8"), cv2.MORPH_OPEN, np.ones((9, 9), "uint8")) > 0
    # Dark places in English can be its own caption plate.
    level = cv2.blur(guide, (7, 7))
    return qa.grow(blank & tone & (level > 150) & (level < 232), 3)


def untouched(source, ref, page, bare, letters=None):
    """Where the source print can be used as it is."""
    guide = beside(source, ref)
    s, g = source.astype(int), guide.astype(int)
    # The white outline of foreign letters cuts gaps into thin lines, too small for bare.
    cut = qa.grow((s - g > 90) & (g < 150), 4) | qa.grow(foreign_strokes(source, guide), 3)
    # Unchanged pixels need no proof beyond that.
    same = cv2.absdiff(page, source) <= 8
    good = bare & (same | ~cut)
    off = cv2.absdiff(cv2.GaussianBlur(source, (0, 0), 1), guide) > 60
    fine = ~qa.grow(off, 3) & ~cut
    if letters is not None:
        # Bare keeps away from the English letters. An outline close to them may be intact.
        good |= qa.grow(letters, 9) & ~letters & fine
    # A fringe of the old fill would show as a dotted line, also at the edge of the zone
    # kept for the English letters. Print under the letters themselves never matches.
    return good | (qa.grow(good, 3) & fine)


def shifted_edges(source, ref, page, letters):
    """Where the page has a panel border of the English scan although the source shows its own.

    The borders of solid black panels can lie more than a few pixels apart in the editions.
    """
    out = np.zeros(page.shape, bool)
    changed = (cv2.absdiff(page, source) > 60) & ~letters
    n, labels, stats, _ = cv2.connectedComponentsWithStats(changed.astype("uint8"))
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        thin, long = min(w, h), max(w, h)
        if long < 60 or thin > 12 or area < 0.4 * w * h:
            continue
        # One side of the strip is paper and the other is solid, in the source as in English.
        m = 12
        side = (np.s_[y : y + h, max(0, x - m) : x], np.s_[y : y + h, x + w : x + w + m]) if h > w else (
            np.s_[max(0, y - m) : y, x : x + w], np.s_[y + h : y + h + m, x : x + w])
        if any(source[s].size == 0 for s in side):
            continue
        levels = [sorted((float(np.percentile(i[s], 10)), float(np.percentile(i[s], 90))) for s in side)
                  for i in (source, ref)]
        if all(dark[1] < 40 and light[0] > 215 for dark, light in levels):
            # The English border can slant away before it differs enough to be noticed.
            a, b = (48, 2) if h > w else (2, 48)
            box = np.s_[max(0, y - a) : y + h + a, max(0, x - b) : x + w + b]
            out[box] |= ~letters[box]
    return out


def split_slivers(page, ref, hole, drawn):
    """Slivers between good print are too thin for pieces of print.

    Where the old fill is wrong there they come from the English scan, else they stay.
    """
    kernel = np.ones((5, 5), "uint8")
    wide, lines = (cv2.morphologyEx(m.astype("uint8"), cv2.MORPH_OPEN, kernel) > 0 for m in (hole, drawn))
    p, g = (cv2.GaussianBlur(i, (0, 0), 1).astype(int) for i in (page, beside(page, ref)))
    wrong = qa.grow(np.abs(p - g) > 45, 1)
    return wide, lines | ((hole | drawn) & ~wide & wrong)


def is_logo(line, series):
    """OCR often loses a letter of a drawn logo."""
    text = line[0].strip().lower()
    return bool(series) and line[3] > 50 and difflib.SequenceMatcher(None, text, series.lower()).ratio() > 0.8


def shows(page, guide):
    """Where the page has a screen of dots which is as dark as the guide."""
    level = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 3)
    mean = cv2.blur(page.astype("f"), (7, 7))
    dots = np.sqrt(np.maximum(0, cv2.blur(page.astype("f") ** 2, (7, 7)) - mean ** 2)) > 12
    return dots & (np.abs(level(page) - level(guide)) < 14)


def print_tones(guide, source, bare, *, guide_soft=None, source_soft=None):
    """How grey the print is for every grey of the scan, learnt where both show the same art."""
    a = (cv2.GaussianBlur(guide.astype("f"), (0, 0), 3) if guide_soft is None else guide_soft)[bare]
    b = (cv2.GaussianBlur(source.astype("f"), (0, 0), 3) if source_soft is None else source_soft)[bare]
    steps = np.arange(4, 256, 8)
    found = native.print_tones_medians(a, b, 400)
    if found is None:
        found = np.array([float(np.median(b[near])) if (near := np.abs(a - k) < 6).sum() > 400 else np.nan
                          for k in steps])
    if np.isnan(found).all():
        return np.arange(256, dtype="f")
    known = ~np.isnan(found)
    return np.interp(np.arange(256), steps[known], np.maximum.accumulate(found[known]))


def dark_print(enlarged, source, guide, bare):
    """Nearly black art of the enlarged scan with the shares of black, grey and white which the print has there."""
    soft = lambda image, sigma: cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)
    if bare.sum() < 20000:
        return enlarged
    fine = soft(enlarged, 0.6)
    ranks = np.linspace(0, int(bare.sum()) - 1, 512).astype(int)
    own, at = np.unique(np.round(np.sort(fine[bare])[ranks], 2), return_index=True)
    out = np.interp(fine, own, np.sort(source[bare].astype("f"))[ranks][at])
    # The scan tells how bright each place is.
    return np.clip(out * np.clip((soft(guide, 8) + 4) / (soft(out, 8) + 4), 0.5, 1.3), 0, 255)


def like_print(enlarged, source, bare, guide=None, *, source_soft3=None):
    """The enlarged scan with dots as soft and greys as dark as those of the print, both learnt where they show the same.

    The model draws hard dots and follows the tone of the scan. Beside a softer edition they would be a patch.
    guide is the scan. Where it is nearly black, fine strokes matter more than dots.
    """
    def spread(image):
        a = image.astype("f")
        return np.sqrt(np.maximum(0, cv2.blur(a * a, (9, 9)) - cv2.blur(a, (9, 9)) ** 2))

    soft = lambda image, sigma: cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)
    tone, dots = soft(source, 4), spread(source)
    screen = bare & (tone > 40) & (tone < 240) & (soft(source, 12) < 238) & (dots > 12)
    if screen.sum() < 20000:
        return enlarged
    sx, sy, sw, sh = cv2.boundingRect(screen.astype("uint8"))
    pad = 6
    sbox = np.s_[max(0, sy - pad) : sy + sh + pad, max(0, sx - pad) : sx + sw + pad]
    sc_sub = screen[sbox]
    dots_sub = dots[sbox][sc_sub]
    harder = lambda image: float(np.median(spread(image[sbox])[sc_sub] / dots_sub))
    if harder(enlarged) < 1.25:
        return enlarged
    level = soft(enlarged, 3)
    aim = native.interp_256(level, print_tones(enlarged, source, bare, guide_soft=level, source_soft=source_soft3))
    ink = (255 - enlarged.astype("f")) * np.clip((255 - aim) / np.maximum(4, 255 - level), 0, 1.3)
    # Pick the best blur sigma on an 8-aligned padded crop around screen, then run full-page blur once.
    H, W = source.shape
    pad_s = 16  # >= pad(6) + reach(sigma=1.1 -> 5)
    by0, by1 = max(0, sy - pad_s), min(H, sy + sh + pad_s)
    bx0, bx1 = max(0, (sx - pad_s) & ~7), min(W, sx + sw + pad_s + 8)
    ink_sub = ink[by0:by1, bx0:bx1]
    rel = np.s_[sbox[0].start - by0 : sbox[0].stop - by0, sbox[1].start - bx0 : sbox[1].stop - bx0]
    def harder_sigma(sigma):
        sub_img = 255 - (ink_sub if not sigma else soft(ink_sub, sigma))
        return float(np.median(spread(sub_img[rel])[sc_sub] / dots_sub))
    best_sigma = min((0, 0.5, 0.65, 0.8, 0.95, 1.1), key=lambda s: abs(harder_sigma(s) - 1))
    best = 255 - (ink if not best_sigma else soft(ink, best_sigma))
    if guide is not None:
        # Fine light strokes on black are a drawing. Blurred like dots they would smudge, and hard they glitter.
        even = np.clip((soft(guide, 20) - 55) / 30, 0, 1)
        best = best * even + dark_print(enlarged, source, guide, bare & (even < 0.5)) * (1 - even)
    return best.clip(0, 255).astype("uint8")


def clean_outlines(page, ref, source, lines, covered, keep=None):
    """The white outline of the letters as clean as in the scan, without the crumbs which repairs leave along it.

    A repair ends where the outline begins, and what is left between the two reads as a second, broken outline.
    covered marks the type itself. keep marks what must not change, such as effects which stay foreign.
    """
    soft = lambda image, sigma: cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref < 140).astype("uint8"))
    boxes = np.zeros(ref.shape, bool)
    for line in lines:
        x, y, u, v = (int(k) for k in line[1])
        boxes[max(0, y - 3) : v + 3, max(0, x - 3) : u + 3] = True
    glyph = (np.bincount(labels[boxes], minlength=n) > 0.7 * stats[:, 4]) & (stats[:, 4] > 25)
    glyph[0] = False
    if not glyph.any():
        return page
    letter = qa.grow(glyph[labels], 2)
    fixed = letter | covered & (page < 250)
    # Other editions which show the same art as the page prove that it is drawn there.
    print_ = np.abs(page.astype("f") - source) < 24
    if keep is not None:
        fixed |= keep
    # A sharp line is darker than its soft copy in the scan, but no crumb: the scan shows a line there as well.
    line = (cv2.morphologyEx(ref, cv2.MORPH_BLACKHAT, np.ones((11, 11), "uint8")) > 55) & ~letter
    n, labels, stats, _ = cv2.connectedComponentsWithStats(line.astype("uint8"))
    # The ground between two outlines looks like one too, but a drawn line goes on away from the letters.
    away = np.bincount(labels[~qa.grow(letter, 9)], minlength=n)
    drawn = (np.maximum(stats[:, 2], stats[:, 3]) >= 16) & (away >= 8)
    drawn[0] = False
    fixed |= qa.grow(drawn[labels], 2) & (page < 235)
    paper = float(np.percentile(ref[qa.grow(letter, 5) & ~letter], 70))
    wide = soft(ref, 2.5)
    ground = (~qa.grow(letter, 6) & (wide > 60) & (wide < paper - 5)).astype("f")
    share = cv2.blur(ground, (9, 9))
    # The lightest screen nearby counts, or a light tile beside a dark one would be taken for the outline.
    near_letter = qa.grow(letter, 10)
    tone_src = np.where(share > 0.5, cv2.blur(wide * ground, (9, 9)) / (share + 1e-4), 0).astype("f")
    tone = native.dilate_ellipse_f32_masked(tone_src, near_letter, 40)
    limit = np.clip((paper + np.minimum(tone, paper)) / 2, 200, 251)
    light = (soft(ref, 0.8) > limit) & (tone > 0) & (tone < paper - 6) & near_letter | letter
    count, parts = cv2.connectedComponents(cv2.morphologyEx(light.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8")))
    joined = np.zeros(count, bool)
    joined[np.unique(parts[letter])] = True
    joined[0] = False
    out = np.where(joined[parts] & ~fixed, 255, page).astype("uint8")
    # Fine dark lines beside a letter which neither the scan nor the foreign print has.
    rim, want = qa.grow(letter, 16) & ~fixed, soft(ref, 1.2)
    if not rim.any():
        return out
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref < 180).astype("uint8"))
    round_ = (stats[:, 4] >= 6) & (np.maximum(stats[:, 2], stats[:, 3]) <= 11) & (stats[:, 4] > 0.5 * stats[:, 2] * stats[:, 3])
    round_[0] = False
    shown = qa.grow((round_ & (native.label_counts_u8(labels, boxes, n) > 0.7 * stats[:, 4]))[labels], 1)
    # A white fleck would show on a grey drawing as much as the crumb did.
    grey = cv2.blur(((ref > 40) & (ref < 225)).astype("f"), (9, 9)) > 0.8
    clear = np.where(grey, ref, 255)
    # Restrict the 3-pass crumb cleanup blur and CC to the 8-aligned padded bbox of rim.
    rx, ry, rw, rh = cv2.boundingRect(rim.astype("uint8"))
    H, W = out.shape
    pad = 12
    by0, by1 = max(0, ry - pad), min(H, ry + rh + pad)
    bx0, bx1 = max(0, (rx - pad) & ~7), min(W, rx + rw + pad + 8)
    rbox = np.s_[by0:by1, bx0:bx1]
    rim_r, want_r, print_r, shown_r, clear_r = rim[rbox], want[rbox], print_[rbox], shown[rbox], clear[rbox]
    out_r = out[rbox].copy()
    drop_r = None
    for dark in (150, 170, 120):
        if drop_r is None:
            drop_r = want_r - soft(out_r, 1.2)
        count, parts, sizes, _ = cv2.connectedComponentsWithStats(((out_r < dark) & rim_r).astype("uint8"))
        if count <= 1:
            continue
        area = np.maximum(1, sizes[:, 4])
        crumb = ((np.maximum(sizes[:, 2], sizes[:, 3]) >= 4) & (area < 200)
                 & (np.bincount(parts.ravel(), drop_r.ravel(), minlength=count) / area > 26)
                 & (native.label_counts_u8(parts, print_r, count) / area < 0.5)
                 # The last dot of an ellipsis is as small as a crumb, but the scan has it as well.
                 & (native.label_counts_u8(parts, shown_r, count) / area < 0.5))
        crumb[0] = False
        if crumb.any():
            chg = qa.grow(crumb[parts], 1) & rim_r & (out_r < want_r)
            if chg.any():
                out_r = np.where(chg, clear_r, out_r).astype("uint8")
                drop_r = None
    out[rbox] = out_r
    return out


def rims(hole, ref, letters, *, ref_soft3=None):
    """The last pixels of the white rim around removed letters, where it stood on an even screen.

    They differ too little from a light screen to be found, but in a row they draw the letter again.
    """
    tone = cv2.GaussianBlur(ref.astype("f"), (0, 0), 3) if ref_soft3 is None else ref_soft3
    solid = cv2.morphologyEx(hole.astype("uint8"), cv2.MORPH_OPEN, np.ones((7, 7), "uint8")) > 0
    drawn = qa.grow(np.abs(cv2.GaussianBlur(ref.astype("f"), (0, 0), 1) - tone) > 22, 1)
    return qa.grow(solid, 3) & ~hole & ~letters & ~drawn & (tone > 60) & (tone < 252)


def undotted(source, ref, letters, *, ref_soft3=None):
    """Paper of a white rim around foreign letters on a light screen, which differs too little from the scan to be told by tone.

    Around it the same screen has dots everywhere, so a patch without any was put there.
    """
    five = np.ones((5, 5), "uint8")
    low, high = cv2.erode(source, five), cv2.dilate(source, five)
    blank = (low > 232) & (high.astype("int16") - low < 14)
    tone = cv2.GaussianBlur(ref.astype("f"), (0, 0), 3) if ref_soft3 is None else ref_soft3
    screen = (tone > 150) & (tone < 252)
    ink = cv2.dilate((source < 60).astype("uint8"), np.ones((41, 41), "uint8")) > 0  # Words are near, or it is just paper.
    clean = (screen & ~letters & ~ink).astype("f")
    share = cv2.blur(clean, (161, 161))
    usual = cv2.blur(blank * clean, (161, 161)) / (share + 1e-4)
    return qa.grow(blank & screen & ink & (share > 0.05) & (usual < 0.02), 2) & ~letters


def better_drawn(page, original, ref, near):
    """Repairs beside removed text which show a drawing of the English page that the first pass has only in pieces."""
    soft = lambda image, sigma: cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)
    off = lambda image: cv2.blur(np.maximum(0, np.abs(soft(image, 1.6) - soft(ref, 1.6)) - 14), (9, 9))
    better = (off(page) < 0.4 * off(original)) & (off(original) > 12) & (cv2.absdiff(page, original) > 40)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(better.astype("uint8"), np.ones((9, 9), "uint8")))
    touches = np.bincount(labels[near], minlength=count) > 0
    touches[0] = False
    seeds = (touches & (stats[:, 4] > 150))[labels]
    # What belongs to the same repair comes along, or half a stroke would be left of it.
    along = (cv2.absdiff(page, original) > 16) & qa.grow(seeds, 24) & (off(page) <= off(original) + 3)
    return cv2.morphologyEx((seeds | along).astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8")) > 0


def with_glow(big, ref, logos):
    """The enlarged scan with title logos as smooth as in the scan. The model draws a soft glow as several edges."""
    out = big.astype("f")
    scan = 0.5 * sharpened_scan(ref).astype("f") + 0.5 * ref  # Sharpened alone it would lose the glow.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref > 110).astype("uint8"))
    for x, y, u, v in logos:
        m = round(0.1 * (v - y))
        box = np.s_[max(0, y - m) : v + m, max(0, x - m) : u + m]
        # The outline of a logo hangs together, and the art around it does not.
        parts = [k for k in np.unique(labels[box]) if k and stats[k][4] > 0.15 * (v - y) ** 2 and stats[k][3] > 0.4 * (v - y)]
        logo = np.isin(labels, parts).astype("uint8")
        logo = cv2.morphologyEx(logo, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        share = cv2.GaussianBlur(qa.grow(logo > 0, 5).astype("f"), (0, 0), 2)
        out = out * (1 - share) + scan * share
    return np.clip(out, 0, 255).astype("uint8")


def title_glow(ref, logos):
    """The slopes of the glow round the titles in these boxes."""
    strips = label_type.gentle_edges(ref)
    area = np.zeros(ref.shape, bool)
    for x, y, u, v in logos:
        m = round(0.25 * (v - y))
        box = np.s_[max(0, y - m) : v + m, max(0, x - m) : u + m]
        # Without a glow there are a few short strips at most. Grey outlines which meet, as in the logo of One Piece, make
        # more of them, up to 3.9 widths together and 1.2 in one. A glow has a longer one (from 1.5) or many more (from 5).
        amount = strips[box].sum() / (u - x)
        if amount > 2 and (amount > 4.5 or cv2.connectedComponentsWithStats(strips[box].astype("uint8"))[2][1:, 4].max() > 1.35 * (u - x)):
            area[box] = strips[box]
    return area


def smooth_glow(page, ref, logos):
    """The page with the glow round its titles as smooth as in the scan, without the stripes a model draws in it.

    Only the slope itself is replaced. The letters and all art stay as they are.
    """
    return label_type.with_glow_of(page, ref, title_glow(ref, logos))


def rebuild_art(page, ref, sources, lines, seen, series="", donors=None, enlarged=None):
    """Replace the fill under removed foreign lettering by print of the same page.

    seen marks where the English scan really shows something. Its crop can be tighter.
    """
    import print_mosaic
    import print_quilt

    pairs = [(alike(thumb(page), thumb(s)), i) for i, s in enumerate(sources) if s.shape == page.shape]
    if not pairs or max(pairs)[0] < 0.6:
        return page, dict(art="no source page")
    source = sources[max(pairs)[1]]
    # The series logo is a drawing. It is never typeset, so it must not be kept as lettering.
    logos = [r[1] for r in lines if is_logo(r, series)]
    lines = [r for r in lines if not is_logo(r, series)]
    letters = without_specks(print_mosaic.lettering_zone(ref, lines), ref, lines)
    letters &= ~spoiled(page, ref)
    hole, drawn = (m & seen for m in print_quilt.damaged_texture(source, ref, page, letters))
    blank = empty_tone(source, ref)
    bare = print_quilt.bare_art(source, ref, letters) & ~blank
    # Print which shows what English shows is better than any repair of it. The old fill
    # around foreign lettering often covered a little of it.
    ref_s3 = cv2.GaussianBlur(ref.astype("f"), (0, 0), 3)
    bald = undotted(source, ref, letters, ref_soft3=ref_s3) & seen
    intact = untouched(source, ref, page, bare, letters) & seen & ~blank & ~bald
    intact |= shifted_edges(source, ref, np.where(intact, source, page), letters)
    page = np.where(intact, source, page)
    hole |= empty_tone(page, ref) & seen & ~letters
    hole, drawn = split_slivers(page, ref, hole & ~intact, drawn & ~intact)
    hole |= (rims(hole | drawn, ref, letters, ref_soft3=ref_s3) & seen) | bald & ~drawn
    cleared = print_quilt.clear_plain(source, ref, page, letters)
    page = clear_margin(source, np.where(seen, cleared, page), seen, ref)
    if not (hole | drawn).any():
        return page, dict(rebuilt=0)
    size, given = int((hole | drawn).sum()), None
    # A thin line over a screen is drawn last, on real print of that screen.
    plain, ink, own = print_quilt.thin_lines(ref, hole | drawn)
    own &= hole | drawn
    hole, drawn = hole & ~own, drawn & ~own
    src_s25 = letters_g4 = screen_prep = None
    if enlarged is not None:
        src_s3 = cv2.GaussianBlur(source.astype("f"), (0, 0), 3)
        big = like_print(enlarged[0], source, bare & enlarged[1], ref, source_soft3=src_s3)
        if big is not enlarged[0]:
            big = with_glow(big, ref, logos)
        tones = print_tones(ref, source, bare & enlarged[1], guide_soft=ref_s3, source_soft=src_s3)
        src_s25 = cv2.GaussianBlur(source.astype("f"), (0, 0), 2.5)
        letters_g4 = qa.grow(letters, 4)
        enlarged = screen_run.toned(big, source, ref, letters, tones,
                                    source_soft=src_s25, letters_g4=letters_g4), enlarged[1]
    if donors is not None or enlarged is not None:
        # What another edition shows needs no rebuilding. Even drawn lines come from print.
        page, given = other_editions.fill(
            source, ref, page, hole, letters, donors(source, max(pairs)[1]) if donors else (), lines=drawn,
            last=enlarged, guide_soft3=ref_s3)
        if enlarged is not None:
            # Dots in step with those around are better than any the model draws.
            drawn_big = given & (page == enlarged[0]) & (page != source)
            fill_mask = cv2.morphologyEx(
                drawn_big.astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")) > 0
            if fill_mask.any():
                screen_prep = screen_run.prepare_fill(source, plain, letters, tones,
                                                      source_soft=src_s25, letters_g4=letters_g4)
                page, _ = screen_run.fill(source, plain, page, fill_mask, letters, tones,
                                          prepared=screen_prep)
        hole, drawn = hole & ~given, drawn & ~given
        if not (hole | drawn | own).any():
            return page, dict(rebuilt=size, donated=1.0, real_print=1.0, lent=given)
    hole |= own
    out, real = print_quilt.rebuild(source, plain, page, hole, bare, lines=drawn, under=None if enlarged is None else (
        enlarged[0], enlarged[1] & ~own))
    # Without print the bare tone of the scan would show, a flat patch in a screen of dots. The page can
    # have its dots there already, and even the line.
    if enlarged is not None:
        rem = (hole | drawn) & ~real
        if rem.any():
            out, run = screen_run.fill(source, plain, out.astype("uint8"), rem, letters, tones,
                                       prepared=screen_prep, source_soft=src_s25, letters_g4=letters_g4)
            real = real | run
    bare_tone = own & ~real
    out = np.where(bare_tone & shows(page, plain), page, out)
    out = np.where(own, np.rint(out * (1 - ink)), out)
    out = np.where(bare_tone & shows(page, ref), page, out).astype("uint8")
    return out, dict(rebuilt=size, **({} if given is None else dict(donated=round(float(given.sum()) / size, 3), lent=given & ~hole)),
                     real_print=round(float(real[hole].mean()), 3) if hole.any() else 0.0)


def removed_text(page, source, rows=(), reach=15):
    """Where the first pass took foreign lettering away. Everywhere else the source print is right.

    rows are the lines read on the source. Of a removed line no letter may stay behind.
    """
    removed = cv2.dilate((cv2.absdiff(page, source) > 40).astype("uint8"), np.ones((reach, reach), "uint8")) > 0
    lines = removed.copy()
    read = []
    for r in rows:
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        ink = source[y:v, x:u] < 128
        if ink.any():
            read.append((r.get("text", "").split(), x, y, u, v, removed[y:v, x:u][ink].mean()))
    # An effect repeated down the page can be read together with a line of dialogue beside it.
    effects = {w[0] for w, *_, part in read if len(w) == 1 and len(w[0]) > 1 and part < 0.1}
    for w, x, y, u, v, part in read:
        if part > 0.5:
            letter = (u - x) / max(1, len(" ".join(w)))
            if len(w) > 1 and w[-1] in effects:
                u = round(u - letter * (len(w[-1]) + 0.5))
            elif len(w) > 1 and w[0] in effects:
                x = round(x + letter * (len(w[0]) + 0.5))
            lines[max(0, y - 3) : v + 3, max(0, x - 3) : u + 3] = True
    return lines


def without_residue(page, ref, original):
    """Ink or gaps which neither English nor the first pass has come from the foreign lettering."""
    ones = np.ones((5, 5), "uint8")
    ink = (page < 140) & (cv2.erode(ref, ones) > 190)
    # New dots of a screen stand elsewhere than the old ones. No pen draws as fine as they are.
    drawn = cv2.dilate(cv2.morphologyEx(ink.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8")), ones) > 0
    ink &= (drawn | (cv2.erode(ref, ones) > 240)) & (original > 200)
    gap = (page > 110) & (cv2.dilate(ref, ones) < 60) & (original < 50)
    return np.where(qa.grow(ink, 2) & (original > 200) | qa.grow(gap, 2) & (original < 50), original, page)


def keeping(area, page, changed):
    """The changed page, but the area as it was."""
    return changed if area is None else np.where(area, page, changed)


def flat_grey(image):
    """Fill of one even grey. Print is made of ink and paper only."""
    ones = np.ones((7, 7), "uint8")
    low, high = cv2.erode(image, ones), cv2.dilate(image, ones)
    return cv2.dilate(((low > 30) & (high < 225) & (high - low < 40)).astype("uint8"), ones) > 0


def newly_dotted(page, original, guide, *, pre=None):
    """Where dots as dark as English took the place of a smooth patch. Print has dots wherever it is grey."""
    def spread(image, size):
        a = image.astype("f")
        return np.sqrt(np.maximum(0, cv2.blur(a * a, (size, size)) - cv2.blur(a, (size, size)) ** 2))

    if pre is not None:
        off0, off1, sp_page, wide2 = pre
    else:
        wide = [cv2.GaussianBlur(image.astype("f"), (0, 0), 4) for image in (page, original, guide)]
        off0, off1 = (cv2.blur(np.abs(image - wide[2]), (15, 15)) for image in wide[:2])
        sp_page, wide2 = spread(page, 9), wide[2]
    orig_f = original.astype("f")
    grey = cv2.blur(orig_f, (5, 5))
    sp_orig = np.sqrt(np.maximum(0, cv2.blur(orig_f * orig_f, (5, 5)) - grey * grey))
    smooth = (sp_orig < 14) & (grey > 90) & (grey < 247)
    return (qa.grow(smooth, 4) & (sp_page > 25) & (off0 < off1 + 10)
            & (wide2 > 90) & (wide2 < 247))


def harmed(page, original, guide, lent=None):
    """Where a repair fits English clearly worse than what the first pass had there.

    The scan was laid onto the first pass, so even a ragged edge shows without any tolerance.
    Shading is compared by its tone, since the scan does not show its dots. lent marks real print
    of another edition. That may be softer than the old fill, but not show anything else.
    """
    out = np.zeros(page.shape, bool)
    changed = cv2.dilate((cv2.absdiff(page, original) > 40).astype("uint8"), np.ones((5, 5), "uint8"))
    x, y, w, h = cv2.boundingRect(changed)
    if not w:
        return out
    # Nothing further away than this has a part in what is asked here.
    sl = np.s_[max(0, y - 48) : y + h + 48, max(0, x - 48) : x + w + 48]
    page, original, guide = page[sl], original[sl], guide[sl]
    own = np.ones(page.shape, bool) if lent is None else ~lent[sl]
    soft = lambda image, sigma: cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)
    fine_guide, wide_guide = soft(guide, 1.2), soft(guide, 4)

    def look(image):
        """Its distance from English in lines and in tone, how much its dots differ, its share of grey, and its detail."""
        a = image.astype("f")
        line = cv2.blur(np.maximum(0, np.abs(cv2.GaussianBlur(a, (0, 0), 1.2) - fine_guide) - 12), (25, 25))
        tone = cv2.blur(np.abs(cv2.GaussianBlur(a, (0, 0), 4) - wide_guide), (15, 15))
        spread = np.sqrt(np.maximum(0, cv2.blur(a * a, (9, 9)) - cv2.blur(a, (9, 9)) ** 2))
        grey = cv2.blur(((image > 40) & (image < 225)).astype("f"), (15, 15))
        fine = cv2.blur(cv2.absdiff(image, cv2.GaussianBlur(image, (0, 0), 1.2)).astype("f"), (15, 15))
        return line, tone, spread, grey, fine

    (line, tone, spread, grey, fine), (line0, tone0, spread0, grey0, fine0) = look(page), look(original)
    before = flat_grey(original)
    worse = (line > 1.25 * line0 + 1) | (tone > tone0 + 10)
    worse |= flat_grey(page) & ~before & own
    # Dots which faded without coming closer to English.
    worse |= (spread0 > 40) & (spread < 0.7 * spread0) & (tone > tone0 - 2) & own
    # A soft copy of a crisp line follows the soft scan better, and is still worse print.
    worse |= (grey > 0.3) & (grey > 1.5 * grey0) & (fine0 > 1.3 * fine) & (tone > tone0 - 12) & own
    # Soft fill of the first pass follows a soft guide well, and is still wrong.
    worse &= (changed[sl] > 0) & ~(cv2.dilate(before.astype("uint8"), np.ones((9, 9), "uint8")) > 0)
    if worse.any():
        worse &= ~newly_dotted(page, original, guide, pre=(tone, tone0, spread, wide_guide))
    out[sl] = worse
    return out


def true_tone(guide, source, untouched, step=8, least=1500, darkest=140, *, wide=None, printed=None, grad=None):
    """The tone each shade of the English scan has in the sharp print, learned where the page still is that print.

    A light screen can be ten levels lighter in the scan. Returns the tone and where it is known.
    """
    if wide is None:
        wide = cv2.GaussianBlur(guide.astype("f"), (0, 0), 4)
    if printed is None:
        printed = cv2.GaussianBlur(source.astype("f"), (0, 0), 4)
    if grad is None:
        grad = cv2.morphologyEx(wide, cv2.MORPH_GRADIENT, np.ones((15, 15), "uint8")) < 14
    calm = grad & (cv2.erode(untouched.astype("uint8"), np.ones((25, 25), "uint8")) > 0)
    if (fast := native.true_tone_apply(wide, printed, calm, step, least, darkest)) is not None:
        return fast
    bins = (wide / step).astype(int)
    target, known = wide.copy(), np.zeros(guide.shape, bool)
    for k in range(darkest // step, 240 // step + 1):
        here = bins == k
        learn = here & calm
        if learn.sum() < least:
            continue
        moves = (printed - wide)[learn]
        if np.subtract(*np.percentile(moves, (75, 25))) > 9:
            continue  # One shade of the scan is several in the print.
        target[here] += np.median(moves)
        known |= here
    return target, known


def even_shift(guide, source, untouched, *, wide=None, printed=None):
    """How much lighter than the scan the print is on even ground, and where that is known. Edges get no shift."""
    if wide is None:
        wide = cv2.GaussianBlur(guide.astype("f"), (0, 0), 4)
    if printed is None:
        printed = cv2.GaussianBlur(source.astype("f"), (0, 0), 4)
    grad = cv2.morphologyEx(wide, cv2.MORPH_GRADIENT, np.ones((15, 15), "uint8")) < 14
    target, known = true_tone(guide, source, untouched, darkest=0, wide=wide, printed=printed, grad=grad)
    calm = known & grad
    return np.where(calm, target - wide, 0), calm


def wrong_shade(ours, source, guide, seen):
    """[(box, area, how far it is off)] of patches which are darker or lighter than the print draws that shade of the scan."""
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 4)
    wide_g, wide_s = soft(guide), soft(source)
    shift, calm = even_shift(guide, source, cv2.absdiff(ours, source) < 24, wide=wide_g, printed=wide_s)
    own, aim = soft(ours), wide_g + shift
    off = own - aim
    # Pale screens have a check of their own. What the print has just so is right, whatever the scan says.
    patch = calm & seen & (aim < 225) & (np.abs(off) > 11) & (np.abs(off) < 60) & (np.abs(own - wide_s) > 8)
    patch = cv2.morphologyEx(patch.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    patch = cv2.morphologyEx(patch, cv2.MORPH_OPEN, np.ones((21, 21), "uint8"))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(patch)
    found = []
    for k in range(1, n):
        x, y, w, h, size = (int(c) for c in stats[k])
        if size > 900:
            found.append(([x, y, x + w, y + h], size, float(np.abs(off[y : y + h, x : x + w][labels[y : y + h, x : x + w] == k]).mean())))
    return found


def in_right_shade(page, source, guide, seen, words=()):
    """page with real print where a repair is a darker or lighter patch on even ground.

    The pieces come from close by, where the foreign print is whole and the scan has the same shade. words are the
    boxes of the English lettering, which stays.
    """
    found = wrong_shade(page, source, guide, seen)
    if not found:
        return page
    import print_quilt

    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 4)
    apart = cv2.absdiff(page, source)
    shift, calm = even_shift(guide, source, apart < 24)
    changed, aim = qa.grow(apart > 24, 3), soft(guide) + shift
    lettered = np.zeros(page.shape, bool)
    for x, y, u, v in words:
        lettered[max(0, y - 8) : v + 8, max(0, x - 8) : u + 8] = True
    near = np.zeros(page.shape, bool)
    for (x, y, u, v), _, _ in found:
        near[max(0, y - 24) : v + 24, max(0, x - 24) : u + 24] = True
    hole = near & calm & changed & (np.abs(soft(page) - aim) > 6)
    hole = cv2.morphologyEx(hole.astype("uint8"), cv2.MORPH_CLOSE, np.ones((15, 15), "uint8")) > 0
    hole = qa.grow(hole, 3) & changed & calm & seen & ~lettered
    bare = ~changed & calm & seen & (np.abs(soft(source) - aim) < 10)
    bare = cv2.erode(bare.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    made, real = print_quilt.rebuild(source, guide, page, hole, bare)
    out = np.where(real, made, page).astype("uint8")
    size = lambda patches: sum(area * off for _, area, off in patches)
    return out if size(wrong_shade(out, source, guide, seen)) < 0.5 * size(found) else page


def without_bleaching(page, original, guide, source, least=4):
    """Take back repairs which followed the lighter tone of the scan and left the dots of a screen too pale."""
    target, known = true_tone(guide, source, cv2.absdiff(original, source) < 24)
    known &= cv2.erode(known.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    if not known.any():
        return page
    off = lambda image: cv2.blur(np.abs(cv2.GaussianBlur(image.astype("f"), (0, 0), 4) - target), (15, 15))
    changed = cv2.absdiff(page, original) > 24
    worse = known & (off(page) > off(original) + least) & qa.grow(changed, 3)
    return np.where(qa.grow(worse, 6), original, page)


def without_harm(page, original, guide, lent=None):
    """Take back every repair which made the page worse, with the whole stroke or patch it belongs to.

    lent marks real print of another edition, in which scraps of the old fill would show as specks.
    """
    worse = harmed(page, original, guide, lent)
    if not worse.any():
        return page
    changed = (cv2.absdiff(page, original) > 40).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(changed, np.ones((3, 3), "uint8")))
    small = np.bincount(labels[worse], minlength=n) > 0.4 * stats[:, 4]
    small[0] = False
    back = (small[labels] | qa.grow(worse, 6)) & ~newly_dotted(page, original, guide)
    return np.where(back, original, page)


def mended_marks(page, guide, source, others, seen, lines):
    """Show small marks whole, such as the dots of an ellipsis, from the first of others which has them so.

    What still is the print of source was never torn, however little the soft scan resembles it.
    """
    import page_audit

    out = page.copy()
    guide = guide.astype("uint8")
    scan = np.rint(page_audit.sharpened(guide, guide, guide < 0)).clip(0, 255).astype("uint8")
    for f in final_check.torn(page, guide, source, seen, lines):
        x, y, u, v = f["box"]
        near = np.s_[max(0, y - 25) : v + 25, max(0, x - 25) : u + 25]
        spot = np.zeros(page.shape, bool)
        spot[max(0, y - 3) : v + 3, max(0, x - 3) : u + 3] = True
        for other in (*others, scan):
            tried = np.where(spot, other, out)
            left = final_check.torn(tried[near], guide[near], 255 - tried[near])
            if not any(k["box"] == [x - near[1].start, y - near[0].start, u - near[1].start, v - near[0].start] for k in left):
                out = tried
                break
    return out


def redrawn_effects_all(ref, source, pages, labels=(), dialogue=()):
    """redrawn_effects() for several versions of the same page, sharing the work on ref and source."""
    removed_list = [removed_text(page, source) for page in pages]
    changed_list = [cv2.absdiff(page, source) > 60 for page in pages]
    named = np.zeros(ref.shape, bool)
    for x, y, u, v in labels:
        m = round(2.5 * (v - y))
        named[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    spoken = np.zeros(ref.shape, bool)
    for x, y, u, v in dialogue:
        spoken[max(0, y) : v, max(0, x) : u] = True
    results = [np.zeros(ref.shape, bool) for _ in pages]
    for r, s in ((ref, source), (255 - ref, 255 - source)):  # They can be white on black as well.
        dark = (r < 110).astype("uint8")
        thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        # Without thin lines, or a stroke which touches one would belong to the drawing.
        n, labels_, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(thick.astype("uint8"), np.ones((5, 5), "uint8")) & dark)
        count = lambda mask, _l=labels_, _n=n: native.label_counts_u8(_l, mask, _n)
        count_inv = lambda mask, _l=labels_, _n=n: native.label_counts_u8(_l, mask, _n, invert=True)
        size = stats[:, 4]
        strokes = (count(thick) > 60) & (size > 100) & (size < 0.004 * ref.size) & (
            count(spoken) < 0.5 * size)
        strokes[0] = False
        if not strokes.any():
            continue
        others = qa.grow(strokes[labels_], 3)
        for k in np.flatnonzero(strokes):  # Lettering stands free on paper or on black. Art does not.
            x, y, w, h = stats[k][:4]
            sl = np.s_[max(0, y - 8) : y + h + 8, max(0, x - 8) : x + w + 8]
            piece = labels_[sl] == k
            ring = qa.grow(piece, 7) & ~qa.grow(piece, 3) & ~others[sl]
            strokes[k] = ring.sum() < 30 or (r[sl][ring] > 190).mean() > 0.75
        if not strokes.any():
            continue
        shared = None
        s_light = s > 200
        for page, removed, changed, result in zip(pages, removed_list, changed_list, results):
            open_ = count_inv(removed)
            # Whatever part of it the source shows decides, however small.
            seen = open_ > np.maximum(0.05 * size, 30)
            gone = strokes & seen & (count(~removed & s_light) > 0.8 * open_)
            if (strokes & ~seen).any():
                near = named | (qa.grow(gone[labels_], 40) if gone.any() else False)
                if shared is None:
                    # What both editions print at the same place is the drawing, whatever was removed around it.
                    shared = count(cv2.dilate((s < 110).astype("uint8"), np.ones((3, 3), "uint8")) > 0) > 0.8 * size
                gone |= strokes & ~seen & ~shared & (count(near) > 0.5 * size)
            if r is not ref and gone.any():
                # The hole in a letter of the logo looks like this too. The first pass took it from
                # the English page as a whole, which it never does with an effect.
                shown = count((255 - page < 110) & changed) > 0.2 * size
                if (gone & shown).any():
                    gone &= ~(shown & (count(cv2.dilate((page > 145).astype("uint8"), np.ones((3, 3), "uint8")) > 0) > 0.95 * size))
            if gone.any():
                result |= qa.grow(gone[labels_], 6)
    if labels:
        # On black the strokes are thin and fuzzy at this size. The drawing shows there in both
        # editions, so a mark beside a name which the source leaves black is lettering.
        n, marks, stats, _ = cv2.connectedComponentsWithStats((ref > 90).astype("uint8"))
        count = lambda mask, _l=marks, _n=n: native.label_counts_u8(_l, mask, _n)
        count_inv = lambda mask, _l=marks, _n=n: native.label_counts_u8(_l, mask, _n, invert=True)
        size = stats[:, 4]
        free = (size > 20) & (size < 0.001 * ref.size) & (count(named) > 0.9 * size) & (count(spoken) < 0.1 * size)
        free[0] = False
        if free.any():
            src_bright = cv2.dilate(source, np.ones((5, 5), "uint8")) > 90
            for removed, result in zip(removed_list, results):
                open_ = count_inv(removed)
                shown = count(~removed & src_bright)
                gone = free & (open_ > 0.5 * size) & (shown < 0.1 * open_)
                if gone.any():
                    beside = qa.grow(gone[marks], 20)
                    gone |= free & (open_ < 0.2 * size) & (count(beside) > 0.5 * size)
                    result |= qa.grow(gone[marks], 4)
    return results


def redrawn_effects(ref, source, page, labels=(), dialogue=()):
    """Japanese effects which English shows and the foreign edition replaced by its own drawing.

    labels are the boxes of the small English names beside them. Where foreign dialogue was
    removed the source cannot tell, so what stands around it or such a name decides.
    dialogue are the boxes of all other English lines.
    """
    return redrawn_effects_all(ref, source, (page,), labels, dialogue)[0]


def kept_effects(ref, source, page):
    """Where our page still is the print of the source and shows strokes which English does not have.

    Those are effects of the foreign edition, left in on purpose. English is plain black or white
    there, so that neither tone nor a letter which is missing on our page looks like one.
    """
    ones = lambda k: np.ones((k, k), "uint8")
    same = cv2.dilate((cv2.absdiff(page, source) > 40).astype("uint8"), ones(5)) == 0
    strokes = cv2.dilate(page, ones(5)).astype(int) - cv2.erode(page, ones(5)) > 120
    plain = (cv2.dilate(ref, ones(7)) < 30) | (cv2.erode(ref, ones(7)) > 243)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((same & strokes & plain).astype("uint8"))
    large = stats[:, 4] >= 40
    large[0] = False
    return same & qa.grow(large[labels], 12)


def without_torn_letters(page, source, ref, effects):
    """Remove strokes of English letters whose other strokes gave way to a kept effect.

    An effect which stays in the foreign edition's redraw can be narrower than the English one.
    """
    ink = page < 170
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    _, letters, _, _ = cv2.connectedComponentsWithStats((ref < 130).astype("uint8"))
    touched = np.bincount(labels[effects], minlength=n)
    printed = np.bincount(labels[source < 200], minlength=n)
    out, count = page.copy(), 0
    for k in np.flatnonzero((touched > 0) & (printed == 0) & (stats[:, 4] >= 25)):
        x, y, w, h, _ = stats[k]
        if not k or max(w, h) > 90:
            continue
        sl = np.s_[max(0, y - 90) : y + h + 90, max(0, x - 90) : x + w + 90]
        mine = labels[sl] == k
        # Only on plain paper, where nothing but lettering can be cut into pieces.
        if source[sl][qa.grow(mine, 2)].min() < 170 or np.median(ref[sl][qa.grow(mine, 5) & ~qa.grow(mine, 2)]) < 230:
            continue
        hit = letters[sl][mine]
        if (hit > 0).mean() < 0.4:
            continue
        # Its letter in the scan, and how much of that is there at all.
        letter = letters[sl] == np.bincount(hit[hit > 0]).argmax()
        if letter.sum() > 4000 or ink[sl][letter].mean() > 0.75:
            continue
        gone = qa.grow(mine, 2)
        out[sl][gone] = source[sl][gone]
        count += 1
    return out, count


def without_remains(page, source, boxes, read):
    """Bring back the print where English has the name of an effect which is not on our page.

    The first pass can have left a sliver of one of its letters. Where the foreign edition has
    text of its own, what differs from it is meant to.
    """
    out = page.copy()
    for x, y, u, v in boxes:
        theirs = np.zeros(page.shape, bool)
        for w in read:
            theirs[max(0, int(w["y"])) : int(w["y"] + w["h"]), max(0, int(w["x"])) : int(w["x"] + w["w"])] = True
        sl = np.s_[max(0, int(y) - 6) : int(v) + 6, max(0, int(x) - 6) : int(u) + 6]
        changed = cv2.absdiff(page[sl], source[sl]) > 24
        # Where more than a sliver differs, the name can stand there after all, tilted or on black.
        if theirs[sl].mean() > 0.1 or changed.mean() > 0.06:
            continue
        changed = qa.grow(changed, 2) & ~theirs[sl]
        out[sl][changed] = source[sl][changed]
    return out


def effect_labels(lines, suppressed):
    """The lines which are names of effects this chapter shows in the foreign edition's redraw.

    The same word can be spoken as well. Lines of dialogue stand centred above each other.
    """
    names = [r for r in lines if suppressed and len(set(final_check.words(r[0]))) <= 2
             and final_check.named(r[0], suppressed)]

    def stacked(a, b):
        x, y, u, v = a[1]
        c, d, e, f = b[1]
        return (max(y, d) - min(v, f) < 0.5 * min(v - y, f - d) and abs(y + v - d - f) > 0.8 * min(v - y, f - d)
                and abs(x + u - c - e) < 0.5 * max(u - x, e - c) and max(v - y, f - d) < 1.6 * min(v - y, f - d))

    others = [r for r in lines if not any(r is k for k in names)]
    return [r for r in names if not any(stacked(r, o) for o in others)]


def without_label_scraps(page, source, lines, suppressed, read, ref):
    """Give the drawing back where the first pass took an English effect label away.

    The label stood on bare drawing, which the foreign print shows. Scraps of it can be left there.
    """
    names = effect_labels(lines, suppressed)
    if not names:
        return page
    placed = placed_names(ref, source, page, names)[1]
    spot = np.zeros(page.shape, bool)
    for _, (x, y, u, v), *_ in names:
        spot[max(0, y - 6) : v + 6, max(0, x - 6) : u + 6] = True
    for row in lines:
        if not any(row is n for n in names):
            x, y, u, v = row[1]
            m = (v - y) // 3
            spot[max(0, y - m) : v + m, max(0, x - m) : u + m] = False
    return np.where(spot & ~placed & ~near_words(page.shape, read), source, page)


def placed_names(ref, source, page, names):
    """Which of these names the first pass put onto the page in English, and where they stand.

    A word can name a second effect, which the foreign edition left out. page is the first pass.
    Japanese strokes in the same box are not on it, so only what it changed is compared.
    """
    placed, where = [], np.zeros(ref.shape, bool)
    for row in names:
        x, y, u, v = (int(c) for c in row[1])
        sl = np.s_[max(0, y - 4) : v + 4, max(0, x - 4) : u + 4]
        changed = qa.grow(cv2.absdiff(page[sl], source[sl]) > 60, 3)
        if changed.size == 0 or changed.mean() < 0.1:
            continue
        english, theirs, ours = (
            cv2.GaussianBlur(i[sl].astype("f"), (0, 0), 1.5)[changed] for i in (ref, source, page))
        if min(english.std(), ours.std()) < 15:
            continue
        like = lambda a, b: float(((a - a.mean()) * (b - b.mean())).mean() / max(a.std() * b.std(), 1.0))
        if like(english, ours) > max(0.85, like(english, theirs) + 0.25):
            placed.append(row)
            where[sl] |= changed
    return placed, where


def print_without(ref, piece, ring, prints):
    """Another edition's print of a place where English shows a Japanese effect, if one drew it anew elsewhere.

    It has to show the drawing around the place, and not the strokes of the effect.
    """
    best = None
    wide = cv2.dilate(piece.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    for image, valid in prints:
        if not valid[wide].all() or not ring.any():
            continue
        off = np.abs(cv2.GaussianBlur(image.astype("f"), (0, 0), 2) - cv2.GaussianBlur(ref.astype("f"), (0, 0), 2))
        dark, light = piece & (ref < 90), piece & (ref > 200)
        ink = dark if (ref[ring] > 128).mean() > 0.5 else light
        if ink.any() and (np.abs(image[ink].astype("f") - ref[ink]) > 90).mean() < 0.7:
            continue  # It shows the effect as well.
        error = float(np.percentile(off[ring], 90))
        if error < 40 and (best is None or error < best[0]):
            best = error, image
    return None if best is None else best[1]


def without_effects(ref, source, page, lines, suppressed, prints=()):
    """The English guide without lettering which this chapter shows in the foreign edition's redraw.

    prints are the other editions laid onto the page, as pairs of an image and where it is valid.
    """
    guide = ref.copy()
    names = effect_labels(lines, suppressed)
    gone = redrawn_effects(ref, source, page, [r[1] for r in names],
                           [r[1] for r in lines if not any(r is k for k in names)])
    placed, where = placed_names(ref, source, page, names)
    names = [r for r in names if not any(r is k for k in placed)]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref < 140).astype("uint8"))
    for r in names:  # Only its letters. Lines of the drawing and dots of a screen can cross the box.
        x, y, u, v = r[1]
        sl = np.s_[max(0, y - 6) : v + 6, max(0, x - 6) : u + 6]
        inside = np.bincount(labels[sl].ravel(), minlength=n)
        letter = (inside > 0.95 * stats[:, 4]) & (stats[:, 4] > 6)
        letter[0] = False
        small = letter & (stats[:, 4] <= 60)
        if small.sum() > 6:  # More than the dots of an ellipsis: that is a screen.
            letter &= ~small
        gone[sl] |= qa.grow(letter[labels[sl]], 3)
    gone &= ~where
    same = ~removed_text(page, source)
    guide[gone & same] = source[gone & same]
    crossed = np.zeros(ref.shape, bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((gone & ~same).astype("uint8"))
    for k in range(1, n):
        x, y, w, h = stats[k][:4]
        sl = np.s_[max(0, y - 8) : y + h + 8, max(0, x - 8) : x + w + 8]
        piece = labels[sl] == k
        ring = qa.grow(piece, 7) & ~gone[sl] & ~where[sl]
        around = ref[sl][ring].astype("f")
        flat = around.size and min((around < 60).mean(), (around > 200).mean()) < 0.05 and (
            (around < 60).mean() > 0.8 or (around > 235).mean() > 0.8)
        if around.size:
            dark, light = (around < 60).mean() > 0.7, (around > 200).mean() > 0.7 and (around > 235).mean() > 0.5
            guide[sl][piece] = 0 if dark else 255 if light else round(float(around.mean()))
            if not flat and (dark or light):  # Lines of the drawing ran on under it.
                shown = print_without(ref[sl], piece, ring, [(i[sl], v[sl]) for i, v in prints])
                if shown is None:
                    crossed[sl] |= piece
                else:
                    guide[sl][piece] = shown[piece]
        if not flat:  # Screentone is rebuilt from print, never painted over.
            gone[sl][piece] = False
    if crossed.any():
        guide = closing.redraw(guide, crossed)
    return guide, [r for r in lines if not any(r is k for k in names)], gone & ~same


def english_drawing(ref, warp, size, lines):
    """The English scan, made crisp, and where it shows the drawing: not at its edge or closing plate."""
    import page_audit

    height, width = ref.shape
    seen = cv2.warpAffine(np.full(size[::-1], 255, "uint8"), warp, (width, height),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    seen = cv2.erode(seen, np.ones((9, 9), "uint8"), borderValue=255) > 0
    crisp = np.rint(page_audit.sharpened(ref, ref, ref < 0)).clip(0, 255).astype("uint8")
    return crisp, seen & ~closing.zone(ref.shape, lines)


def without_loose(page, original, area):
    """Without ink in this area which the first pass does not have and which touches nothing it has."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((page < 180).astype("uint8"))
    new = np.bincount(labels[area & (original > 200)], minlength=n) > 0.95 * stats[:, 4]
    new[0] = False
    return np.where(qa.grow(new[labels], 2) & area & (original > 200), original, page)


def without_foreign_rest(page, source, ref, rows, corner):
    """Without pieces of foreign lettering, such as its outline, which stand alone since the rest is gone.

    In the source they hang together with more. A mark of the drawing stands as alone there as here, and
    English shows it, except in the corner of its closing strip. Only on solid black or bare paper:
    the dots and strokes of shading stand alone as well.
    """
    out = page.copy()
    zone = near_words(page.shape, rows, wide=True)
    if not zone.any():
        return out
    unclear = np.zeros(page.shape, bool) if corner is None else corner
    for sign in (1, -1):  # White pieces on black, and black ones on white.
        ours, theirs, guide = ((i if sign > 0 else 255 - i) for i in (page, source, ref.astype("uint8")))
        n, labels, stats, _ = cv2.connectedComponentsWithStats((ours > 80).astype("uint8"))
        size = stats[:, 4]
        inside = np.bincount(labels[zone], minlength=n) == size
        inside[0] = False
        # A line which runs off the page belongs to the drawing.
        inside &= (stats[:, 0] > 1) & (stats[:, 1] > 1) & (stats[:, 0] + stats[:, 2] < page.shape[1] - 1) & (
            stats[:, 1] + stats[:, 3] < page.shape[0] - 1)
        if not inside.any():
            continue
        crowded = cv2.blur((ours > 80).astype("f"), (41, 41)) > 0.12
        _, whole, large, _ = cv2.connectedComponentsWithStats((theirs > 80).astype("uint8"))
        for k in np.flatnonzero(inside):
            x, y, w, h = stats[k, :4]
            place = np.s_[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4]
            piece = labels[place] == k
            hung = large[np.unique(whole[place][piece & (whole[place] > 0)]), 4]
            ring = lambda m: cv2.dilate(piece.astype("uint8"), np.ones((m, m), "uint8")) > 0
            around = ring(9) & ~ring(3)  # Not its own soft edge. Pale dots nearby are shading.
            if (not len(hung) or hung.max() < 4 * size[k] or (ours[place][around] < 25).mean() < 0.85
                    or crowded[place][piece].mean() > 0.5
                    or not unclear[place][piece].all() and guide[place][piece].mean() > 30):
                continue
            out[place][cv2.dilate(piece.astype("uint8"), np.ones((3, 3), "uint8")) > 0] = 0 if sign > 0 else 255
    return out


def closing_corner(shape, lines):
    """Where English prints its closing strip with the frame around it, without the dialogue beside it."""
    corner = closing.zone(shape, lines, 6.5, 3.2)
    plate = closing.plate_lines(shape, lines)
    for k, (_, (x, y, u, v), _, h) in enumerate(lines):
        if k not in plate:
            corner[max(0, y - 9) : v + 9, max(0, x - 9) : u + 9] = False
    return corner


def near_words(shape, rows, reach=14, wide=False):
    """Around everything read on the foreign page. Elsewhere its print is the drawing itself.

    wide counts in the outlines and long tails of large words.
    """
    out = np.zeros(shape, bool)
    for r in rows:
        x, y, u, v = (round(c) for c in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        m = max(reach, round(0.7 * r["h"])) if wide else reach
        out[max(0, y - m) : max(0, v + m), max(0, x - m) : max(0, u + m)] = True
    return out


def caption_gone(page, source, rows):
    """Whether the first pass already drew what the foreign closing caption covered."""
    marks = [r for r in rows if r["y"] > 0.82 * len(source) and transplant.SRC_END.search(r["text"])]
    for r in marks:
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        here = source[y:v, x:u]
        level = np.median(here)
        ink = np.abs(here.astype("f") - level) > 90
        gone = cv2.absdiff(page[y:v, x:u], here) > 60
        if not ink.any() or gone[ink].mean() < 0.6:
            return False
        # The English plate covers a part of the line, and only that part is gone then.
        wide = max(8, round(1.5 * (v - y)))
        for a in range(0, u - x, wide):
            part = ink[:, a : a + wide]
            if part.sum() > 0.02 * wide * (v - y) and gone[:, a : a + wide][part].mean() < 0.25:
                return False
    return bool(marks) and not lines_stop(page, source, marks)


def lines_stop(page, source, marks):
    """Whether these words were only painted white although lines of the drawing run into them."""
    words = np.zeros(source.shape, bool)
    for r in marks:
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        words[y:v, x:u] = True
    ink = page < 128
    if not words.any() or ink[words].mean() > 0.01:
        return False
    h = round(max(r["h"] for r in marks))
    # The whole place between and around the letters, not only the pixels which changed.
    new = (cv2.absdiff(page, source) > 60) & qa.grow(words, h)
    new = cv2.morphologyEx(new.astype("uint8"), cv2.MORPH_CLOSE, np.ones((h | 1, h | 1), "uint8")) > 0
    inner = ink & (cv2.erode(new.astype("uint8"), np.ones((9, 9), "uint8"), borderValue=1) > 0)
    n, labels = cv2.connectedComponents((ink & qa.grow(new, 3) & ~new).astype("uint8"))
    return sum(not (qa.grow(labels == k, 12) & inner).any() for k in range(1, n)) >= 3


def foreign_plate(shape, rows):
    """Where the source edition prints its own closing plate. The first pass sets English words in it."""
    plate = np.zeros(shape, bool)
    for r in rows:
        if r["y"] > 0.82 * shape[0] and transplant.SRC_END.search(r["text"]):
            x, y, u, v = (round(max(0, k)) for k in (
                r["x"] - 1.6 * r["h"], r["y"] - r["h"], r["x"] + r["w"] + 1.6 * r["h"], r["y"] + 2 * r["h"]))
            plate[y:v, x:u] = True
    return plate


def clear_margin(source, page, seen, ref=None):
    """Remove the rest of foreign letters which reach past the edge of the English scan.

    Where English shows the page their other half is gone already.
    """
    out = page.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats((source < 160).astype("uint8"))
    outside = np.bincount(labels[~seen], minlength=n)
    inside = stats[:, 4] - outside
    gone = np.bincount(labels[seen & (page > 200)], minlength=n)
    if ref is not None:
        # An English letter can stand on the other half. Art shows in both editions.
        # Specks of a dot screen are too small to compare.
        light = np.bincount(labels[seen & (ref > 200)], minlength=n)
        foreign = (light > 0.2 * inside) & (inside > 60) & (stats[:, 4] > 150)
    else:
        foreign = False
    stale = (outside > 0) & (inside > 0) & ((gone > 0.8 * inside) | foreign) & (stats[:, 4] < 0.01 * page.size)
    stale[0] = False
    out[qa.grow(stale[labels], 2) & ~seen] = 255
    return out


def clear_black_plate(page, marks):
    """Remove closing words which stand on solid black. English can have its own words there."""
    done = 0
    for r in marks:
        x, y, u, v = (int(k) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        # The black strip can be hardly higher than its words.
        for share in (0.6, 0.4, 0.25, 0.15):
            m = round(share * r["h"])
            top, left = max(0, y - m), max(0, x - m)
            part = page[top : v + m, left : u + m]
            rim = np.ones(part.shape, bool)
            # The page edge itself is no rim.
            rim[3 if top else 0 : -3 if v + m < len(page) else None,
                3 if left else 0 : -3 if u + m < page.shape[1] else None] = False
            if rim.any() and part[rim].max() < 20:
                done += int((part > 5).sum())
                part[:] = 0
                break
    return done


def clear_teaser(page, ref, rows, lines, source):
    """Remove foreign words where the English page prints its own closing plate on black.

    They can say anything, such as a teaser for the next chapter. Whatever is bright there
    and is not part of the drawing English shows is lettering.
    """
    import page_audit

    height, width = page.shape
    plates = [(box, h) for text, box, _, h in lines if transplant.END_PLATE.search(text) and box[1] > 0.85 * height]
    done = 0
    for (x, y, u, v), h in plates:
        plate = page_audit.plate_on_black(ref, source, (x, y, u, v), h)
        if plate is None:
            continue
        m = round(2.2 * h)
        area = plate.copy()
        for r in rows:
            a, b, c, d = (round(k) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
            k = round(0.5 * r["h"])
            if a - k < u + m and c + k > x - m and b - k < v + m and d + k > y - m:
                area[max(0, b - k) : d + k, max(0, a - k) : c + k] = True
        drawing = page_audit.beside_plate(ref, plate)
        bright = (page > 40).astype("uint8")
        inside = (bright > 0) & area & ~drawing
        # Letters and their rims are thick. A thin line of the drawing may cross them and stays.
        core = cv2.morphologyEx(inside.astype("uint8"), cv2.MORPH_OPEN, np.ones((5, 5), "uint8"))
        spot = inside & qa.grow(core, 5)
        # Letters cut off by an older fill can be thin too, but they touch nothing around.
        n, labels, stats, _ = cv2.connectedComponentsWithStats((page > 12).astype("uint8"))
        alone = np.bincount(labels[area & ~drawing], minlength=n) > 0.95 * stats[:, 4]
        alone[0] = False
        spot |= alone[labels]
        spot |= qa.grow(spot, 2) & area & ~drawing & (page < 200)
        done += int((page[spot] > 40).sum())
        page[spot] = 0
    return done


def clear_drawn_caption(page, ref, source, marks, lines):
    """Remove closing words which stand on a drawing where English has its own plate.

    English shows nothing of the drawing there. The source shows all but the letters themselves.
    """
    height, width = page.shape
    letters, area = np.zeros(page.shape, "uint8"), np.zeros(page.shape, bool)
    plates = [(box, h) for text, box, _, h in lines if transplant.END_PLATE.search(text)]
    for r in marks:
        m = round(0.35 * r["h"])
        x, y, u, v = (int(k) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        box = np.s_[max(0, y - m) : v + m, max(0, x - m) : u + m]
        near = [b for b, h in plates if b[0] - 3 * h < u and b[2] + 3 * h > x and b[1] - 3 * h < v and b[3] + 3 * h > y]
        if not near:
            continue
        # The words are bold. Drawn lines which touch them are thinner.
        dark = (source[box] < 140).astype("uint8")
        bold = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((4, 4), "uint8"))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(bold, np.ones((3, 3), "uint8")) & dark)
        tall = (stats[:, 3] > 0.3 * r["h"]) & (stats[:, 3] < 1.5 * r["h"]) & (stats[:, 4] > 0.06 * r["h"] ** 2)
        tall[0] = False
        letters[box] |= tall[labels].astype("uint8")
        area[box] = True
        for a, b, c, d in near:
            k = round(1.6 * (d - b))
            area[max(0, b - k) : d + k, max(0, a - k) : c + k] = True
    if not letters.any():
        return 0
    letters = qa.grow(letters > 0, 4).astype("uint8")
    clean = cv2.inpaint(source, letters, 5, cv2.INPAINT_TELEA)
    # Outside the English plate the page is repaired already.
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ref < 60).astype("uint8"))
    plate = np.zeros(page.shape, bool)
    for (a, b, c, d), h in plates:
        for k in np.unique(labels[max(0, b) : d, max(0, a) : c]):
            x, y, w, t = stats[k][:4]
            if k and x < a and x + w > c and y < b and w < 2 * (c - a):
                plate[max(0, y - 6) : y + t + 6, max(0, x - 6) : x + w + 6] = True
    # Letters can reach a little over its edge.
    rest = (letters > 0) & (source < 140) & (page < 140) & qa.grow(plate, 14)
    area = (area & plate) | (qa.grow(rest, 3) & (letters > 0))
    # Smudges on white paper are no drawing.
    around = cv2.blur(np.where(letters > 0, 255, source).astype("f"), (41, 41)) > 225
    clean[around & (letters > 0) & (clean > 110)] = 255
    done = int((page[area] != clean[area]).sum())
    page[area] = clean[area]
    return done


def beyond_english(page, source, seen, rows=()):
    """The source print where the English scan ends before the page does.

    What was matched to English there only follows the last row of the scan. Foreign words stay removed.
    """
    beyond = ~cv2.erode(seen.astype("uint8"), np.ones((5, 5), "uint8"), borderValue=1).astype(bool)
    for r in rows:
        if final_check.words(r["text"]) or len(final_check.plain(r["text"])) > 1:
            m = round(0.5 * r["h"])
            beyond[max(0, round(r["y"]) - m) : round(r["y"] + r["h"]) + m,
                   max(0, round(r["x"]) - m) : round(r["x"] + r["w"]) + m] = False
    return np.where(beyond, source, page)


def notes_beyond(source, seen, rows):
    """Foreign lines on bare paper which reach past the edge of the English scan, as boxes.

    They are notes in the margin. English has cut the place off, so nothing else can tell that they do not belong.
    """
    height, width = source.shape
    result = []
    for r in rows:
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        if len(final_check.plain(r["text"])) < 2 or not seen[y:v, x:u].size or seen[y:v, x:u].mean() > 0.9:
            continue
        m = max(4, round(0.35 * r["h"]))
        a, b, c, d = max(0, x - m), max(0, y - m), min(width, u + m), min(height, v + m)
        # The lines of one note stand close together, so the letters above and below may reach in.
        # Anything else there is a drawing, and small words beside an effect are no note.
        rim = source[b:d, a:c].copy()
        for o in rows:
            left, top, right, foot = (round(k) for k in (o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]))
            rim[max(0, top - 4 - b) : max(0, foot + 4 - b), max(0, left - 4 - a) : max(0, right + 4 - a)] = 255
        if (rim > 200).mean() > 0.985 and (source[y:v, x:u] > 200).mean() > 0.5:
            result.append((a, b, c, d))
    return result


def cut_words(page, source, ref, seen, rows):
    """What is left on bare paper of foreign words which reach past the edge of the English scan, as a mask.

    English has its own words there, but they begin at its edge. The foreign letters before that stayed.
    """
    left = np.zeros(page.shape, bool)
    for r in rows:
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        if not final_check.words(r["text"]) or not seen[y:v, x:u].size or not 0.3 < seen[y:v, x:u].mean() < 1:
            continue
        ink = (source[y:v, x:u] < 128) & seen[y:v, x:u]
        if not ink.any() or (page[y:v, x:u][ink] > 200).mean() < 0.15:
            continue  # A name which is written the same.
        h, lean = r["h"], np.tan(r.get("r", 0) or 0)
        a, c = max(0, round(x - h)), min(page.shape[1], round(u + h))
        reach = round(0.6 * h + abs(lean) * (c - a) / 2)
        b, d = max(0, y - reach), min(len(page), v + reach)
        n, labels, stats, middle = cv2.connectedComponentsWithStats((source[b:d, a:c] < 160).astype("uint8"))
        out = ~seen[b:d, a:c]
        for k in np.unique(labels[out & (labels > 0)]):
            (left_, top, w, high, _), (mx, my) = stats[k], middle[k]
            axis = (y + v) / 2 - b + lean * (mx + a - (x + u) / 2)
            piece = labels == k
            ring = qa.grow(piece, 7) & ~qa.grow(piece, 3) & (labels == 0)
            if (0.25 * h < high < 1.3 * h and w < 1.6 * h and abs(my - axis) < 0.35 * h and top > 0 and top + high < d - b
                    and ring.any() and (source[b:d, a:c][ring] > 200).mean() > 0.97):
                left[b:d, a:c] |= qa.grow(piece, 5) & (out | (ref[b:d, a:c] > 200))
    return left & (page < 255)


def clear_plate(page, ref, rows, lines=(), source=None, seen=None):
    """Remove the source edition's closing caption. English has bare paper or its own plate there.

    A last drawing or balloon can stand beside the caption. English shows it too, so it stays.
    """
    if closing.open_plate(page, ref, source, rows, lines, seen):
        return 1
    done = 0
    height, width = page.shape
    marks = [r for r in rows if transplant.SRC_END.search(r["text"]) and r["y"] > 0.85 * height]
    if not marks:
        return clear_teaser(page, ref, rows, lines, page if source is None else source)
    if done := clear_teaser(page, ref, rows, lines, page if source is None else source):
        return done
    top = min(r["y"] for r in rows if r["y"] > 0.85 * height and any(
        abs(r["y"] - m["y"]) < 3 * max(m["h"], r["h"]) for m in marks))
    # Everything below the last panel border belongs to the plate. Slanted captions can reach
    # into the panel, so only the closing words themselves limit the search.
    dark = np.flatnonzero((page[: int(min(m["y"] for m in marks)) + 1] < 110).mean(1) > 0.6)
    start = (int(dark[-1]) + 3) if len(dark) and dark[-1] > 0.8 * height else int(top) - 12
    done = clear_black_plate(page, marks)
    if done:
        return done
    # A caption printed over the drawing has no plate. The art repair removes it.
    # Light screentone is drawing too, so only really white paper counts.
    if not (ref[start:] > 240).mean() > 0.5:
        return clear_drawn_caption(page, ref, source, marks, lines) if source is not None else done
    strip = page[start:]
    drawn = ref < 150
    # Faint shading is far lighter than a line, but still darker than the paper around it.
    shaded = cv2.blur(ref, (9, 9)) < 246
    for text, (x, y, u, v), _, h in lines:
        if transplant.END_PLATE.search(text):
            m = round(1.5 * h)
            for mask in (drawn, shaded):
                mask[max(0, y - m) : v + m, max(0, x - m) : u + m] = False
    # Its loose dots match nothing by themselves. Only the caption's own place is cleared there.
    shaded = qa.grow(shaded, 15)
    for r in rows:
        if r["y"] >= top:
            m = 0.6 * r["h"]
            x, y, u, v = (round(max(0, k)) for k in (r["x"] - m, r["y"] - m, r["x"] + r["w"] + m, r["y"] + r["h"] + m))
            shaded[y:v, x:u] = False
    shared = qa.grow(drawn, 4)[start:]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((strip < 200).astype("uint8"))
    keep = np.bincount(labels[shared], minlength=n) > 0.7 * stats[:, 4]
    keep[0] = False
    gone = ~qa.grow(keep[labels], 3) & ~shaded[start:]
    done = int((strip[gone] < 250).sum())
    strip[gone] = 255
    return done


def with_marks(page, ref, scan, records):
    """Bring back small marks of the drawing which stood between or inside typeset letters."""
    out = page.copy()
    for f in final_check.marks(page, ref, records):
        x, y, u, v = f["box"]
        sl = np.s_[max(0, y - 2) : v + 2, max(0, x - 2) : u + 2]
        out[sl] = np.minimum(out[sl], scan[sl])
    return out


def letter_tips(page, before, records):
    """Ends of old letters which a new, narrower one left standing on plain paper, as (slice, mask, text).

    The ink is still that of before, but cut off from the letter it belonged to.
    """
    tips, known = [], set()
    n, was, stats, _ = cv2.connectedComponentsWithStats((before < 200).astype("uint8"))
    l, t, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]

    def letters_of(box):
        """Which pieces are letters of the line in this box."""
        x, y, u, v = map(int, box)
        return ((np.minimum(u, l + w) - np.maximum(x, l) > 0.9 * w) & (np.minimum(v, t + h) - np.maximum(y, t) > 0.8 * h)
                & (h > 0.3 * (v - y)))

    owners = np.zeros(n, int)  # How many lines each piece is a letter of.
    for r in records:
        if r.get("accepted"):
            owners += letters_of(r["box"])
    for r in records:
        if not r.get("accepted") or r.get("white"):
            continue
        x, y, u, v = (int(c) for c in r["box"])
        m = (v - y) // 2
        sl = np.s_[max(0, y - m) : v + m, max(0, x - m) : u + m]
        new, old, owner = page[sl], before[sl], was[sl]
        kept = cv2.absdiff(new, old) < 9
        marks_at = [x + (i + 0.5) * (u - x) / len(r["text"]) for i, ch in enumerate(r["text"]) if ch in "'\u2019\""]
        # The other letters of the line are no drawing beside a sliver.
        letter = letters_of(r["box"])
        others = owners - letter > 0
        letter[0] = False
        others[0] = False
        others &= ~letter
        most = max(1.0, (v - y) / 55) ** 2  # Large letters leave larger ends.
        count, labels, sizes, _ = cv2.connectedComponentsWithStats((new < 200).astype("uint8"))
        for k in range(1, count):
            piece = labels == k
            # The side of a letter is tall and thin. An apostrophe, which must stay, is much shorter.
            sliver = sizes[k, 3] > 0.45 * (v - y) and sizes[k, 2] < 0.25 * sizes[k, 3]
            if sizes[k, 4] > (60 if sliver or most > 2 else 30) * most or new[piece].min() > 170 or not kept[piece].all():
                continue
            middle = sizes[k, 0] + sizes[k, 2] / 2 + sl[1].start
            if not sliver and sizes[k, 1] + sl[0].start < (y + v) / 2 and any(
                    abs(middle - place) < 1.5 * (u - x) / len(r["text"]) for place in marks_at):
                continue  # This can be the apostrophe itself, once joined to the letter beside it.
            c = int(np.bincount(owner[piece]).argmax())
            left, top, wide, high, size = stats[c]
            inside = min(u, left + wide) - max(x, left) > 0.7 * wide and min(v, top + high) - max(y, top) > 0.7 * high
            if c == 0 or size < 4 * sizes[k, 4] or high > 1.3 * (v - y) or not inside:
                continue
            whole = owner == c
            if not (whole & qa.grow(piece, 2) & (new > old.astype(int) + 20)).any():
                continue  # Nothing was taken away beside it.
            around = qa.grow(piece, 8) & ~qa.grow(piece, 1)
            beside = letter[owner] & ~whole & sliver
            # Neither the pale edge of the old letter itself nor the line above or below is a drawing.
            drawing = around & (new < 235) & kept & ~qa.grow(whole, 1) & ~qa.grow(beside, 1) & ~qa.grow(others[owner], 1)
            around &= (kept | (new > 235)) & ~beside  # Thick new letters close by are no drawing either.
            if drawing.sum() > 0.02 * around.sum() or (new[around] > 235).mean() < 0.5:
                continue
            place = (int(sizes[k, 0]) + sl[1].start, int(sizes[k, 1]) + sl[0].start)
            if place not in known:
                known.add(place)
                tips.append((sl, qa.grow(piece, 1) & whole | piece, r["text"]))
                # Its soft edge goes with it, but no pixel of the new letters.
                tips[-1][1][:] |= qa.grow(piece, 1) & kept & (new > 200)
    return tips


def without_tips(page, before, records):
    out = page.copy()
    for sl, piece, _ in letter_tips(page, before, records):
        out[sl][piece & (cv2.absdiff(page[sl], before[sl]) < 9)] = 255
    return out


def without_scraps(out, restored, broken, ref, records, owned):
    """Take away what restore_lettering brought along beside the letters, once a line is set anew.

    The sharpened scan turns the faint art around a line into dark scraps. Beside the type, which owned
    marks, the page need not be darker than it was before. Only a mark as dark as the letters stays, and
    a line which could not be set.
    """
    result, stays = out.copy(), owned.copy()
    for r in records:
        if not r.get("accepted"):
            x, y, u, v = (int(c) for c in r["box"])
            stays[max(0, y - 3) : v + 3, max(0, x - 3) : u + 3] = True
    pasted = (restored.astype(int) + 16 < broken) & ~stays
    for r in records:
        if not r.get("accepted") or r.get("white"):
            continue
        x, y, u, v = (int(c) for c in r["box"])
        m = (v - y) // 2
        near = np.s_[max(0, y - m) : v + m, max(0, x - m) : u + m]
        if not pasted[near].any():
            continue
        ink = float(np.percentile(ref[y:v, x:u], 8))
        scrap = pasted[near] & ~qa.grow(ref[near] < ink + 0.12 * (255 - ink), 3)
        result[near][scrap] = np.maximum(result[near], broken[near])[scrap]
    return result


def restore_lettering(page, ref, lines, scan, kept=None, effects=None, first=None):
    """Show small lettering which the transplant broke as English prints it.

    Without this a line which cannot be typeset stays unreadable.
    kept is the foreign page whose own sound effects were left in on purpose. Where our page
    still shows it, English lettering was never meant to stand. effects marks their strokes:
    a Japanese one read together with a line of English is not part of that line.
    first is the page before its art was rebuilt. Where that shows the line unbroken it is the
    better print: over a dot screen the scan would bring a white box along.
    """
    out, zones, broken, whole = page.copy(), [], [], []
    for text, (x, y, u, v), poly, h in lines:
        if transplant.END_PLATE.search(text):
            continue
        sl = np.s_[y:v, x:u]
        zone = np.zeros((v - y, u - x), "uint8")
        cv2.fillConvexPoly(zone, np.asarray(poly, "int32"), 1)
        zone = qa.grow(zone > 0, 1)
        if effects is not None:
            zone &= ~effects[sl]
        ink = zone & (ref[sl] < 128)

        def missing(image):
            p, g = (cv2.GaussianBlur(i[sl], (0, 0), 1).astype(int) for i in (image, ref))
            # Best agreement over small moves, since lettering may stand a little beside the guide.
            return min(float((np.roll(p, move, (0, 1))[ink] > g[ink] + 60).mean()) if ink.any() else 0.0
                       for move in [(a, b) for a in range(-2, 3) for b in range(-2, 3)])

        lost = missing(page)
        # Specks of a screen between the letters are no better than a hole in one.
        paper = zone & (cv2.erode(ref[sl], np.ones((5, 5), "uint8")) > 215)
        dirty = first is not None and paper.sum() > 30 and (first[sl][paper] < 190).mean() > 0.04
        whole.append(first is not None and ink.any() and missing(first) < 0.05 and not dirty)
        zones.append((sl, zone, h))
        foreign = kept is not None and zone.any() and (cv2.absdiff(page[sl], kept[sl])[zone] > 40).mean() < 0.02
        broken.append(lost >= 0.05 and not foreign)

    def close(a, b):
        (p, q), (s, t) = a[0], b[0]
        gap = max(p.start, s.start) - min(p.stop, s.stop)
        return gap < 0.8 * min(a[2], b[2]) and min(q.stop, t.stop) - max(q.start, t.start) > 0.3 * min(
            q.stop - q.start, t.stop - t.start) and max(a[2], b[2]) < 1.5 * min(a[2], b[2])

    # The rest of the balloon follows, or sharp and soft lines would alternate in it.
    waiting = [i for i, b in enumerate(broken) if b]
    while waiting:
        i = waiting.pop()
        for j in range(len(zones)):
            if not broken[j] and close(zones[i], zones[j]):
                broken[j] = True
                waiting.append(j)
    for (sl, zone, _), bad, good in zip(zones, broken, whole):
        if bad and not good:
            # A comma reaches below the line. On plain paper the scan can show that as well.
            ring = qa.grow(zone, max(1, round(0.25 * h))) & ~zone
            if ring.any() and (ref[sl][ring] > 215).mean() > 0.8:
                zone = zone | ring
        if bad:
            out[sl][zone] = (first if good else scan)[sl][zone]
    return out, sum(broken)


def crisp(page, ref, lines, fixed, source=None):
    """Give solid shapes beside lettering their hard edges back.

    What only the small English scan shows, such as black cloth between two words or a line
    which no font fits, is soft. Ink and paper have no greys between them, so the outline can be
    drawn harder. Only shapes with a black core count: a screen is grey in that scan, and faint
    strokes would be lost. fixed marks type, and what equals the foreign source is print already.
    """
    zone, glowing = np.zeros(page.shape, bool), np.zeros(page.shape, bool)
    # The glow round a title fades from white to black over many pixels. The soft edge of a letter does not.
    glow = label_type.slopes(ref) & qa.grow(ref > 215, 5) & qa.grow(ref < 40, 5)
    for _, (x, y, u, v), poly, h in lines:
        q = np.asarray(poly) + (x, y)
        m = round(0.5 * h)
        box = np.s_[max(0, q[:, 1].min() - m) : q[:, 1].max() + m, max(0, q[:, 0].min() - m) : q[:, 0].max() + m]
        zone[box] = True
        if glow[box].size and glow[box].mean() > 0.003:
            glowing[box] = True
    zone &= ~glowing
    zone &= type_area(page.shape, lines) & ~fixed & (cv2.blur(((ref < 60) | (ref > 205)).astype("f"), (25, 25)) > 0.55)
    # The grey of a soft edge lies between black and white. Other grey is texture, such as
    # foliage, which would turn into black blots.
    texture = (ref > 70) & (ref < 195) & ~(qa.grow(ref < 60, 3) & qa.grow(ref > 205, 3))
    texture |= (ref > 30) & (ref <= 70) & ~qa.grow(ref > 170, 4)
    zone &= cv2.blur(texture.astype("f"), (15, 15)) < 0.1
    if source is not None:
        zone &= qa.grow(cv2.absdiff(page, source) > 24, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(((page < 200) & zone).astype("uint8"))
    grey = cv2.erode(((page > 45) & (page < 215)).astype("uint8"), np.ones((2, 2), "uint8")) > 0
    core = np.bincount(labels[page < 70], minlength=n)
    soft = np.bincount(labels[grey], minlength=n)
    pen = np.bincount(labels[cv2.erode((page < 110).astype("uint8"), np.ones((3, 3), "uint8")) > 0], minlength=n)
    good = (stats[:, 4] >= 80) & (core >= 9) & (soft >= 3) & (pen > 0)
    good[0] = False
    take = zone & qa.grow(good[labels], 2)
    level = page.astype("f")
    # A gap too small for that scan never got black in it. It is as black as the cloth around.
    # A full stop stands alone on paper. Dots of a screen have neither beside them.
    cloth = cv2.dilate(cv2.erode((page < 60).astype("uint8"), np.ones((7, 7), "uint8")), np.ones((41, 41), "uint8")) > 0
    low = np.full(n, 255.0)
    np.minimum.at(low, labels.ravel(), page.ravel())
    speck = (stats[:, 4] < 80) & (low < 165)
    speck[0] = False
    for k in np.flatnonzero(speck):
        x, y, w, h = stats[k][:4]
        sl = np.s_[max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6]
        mark = labels[sl] == k
        if not grey[sl][mark].any():
            continue
        # The English scan has no dots of a screen, so a dark spot on paper there is a mark.
        ring = np.median(ref[sl][qa.grow(mark, 5) & ~qa.grow(mark, 2)])
        spot = ref[sl][mark].min()
        alone = low[k] < 110 and spot < 110 and ring > 215
        if not alone and not (cloth[sl][mark].all() and spot < min(130, max(ring - 40, 90))):
            continue
        around = qa.grow(mark, 2) & zone[sl]
        level[sl][around] = 255 - (255 - level[sl][around]) * 255 / (255 - low[k])
        take[sl] |= around
    # Edges of real print are hard already, and dots of a screen beside a shape are no part of it.
    take &= qa.grow(grey, 3) & qa.grow(ref < 150, 3)
    out = page.copy()
    out[take] = np.rint(((level[take] - 125) * 2.6 + 125).clip(0, 255)).astype("uint8")
    return out


def without_end_matter(source, art, ref, hidden, shown, words, grain=None):
    """The foreign page with the drawing of the English one where its end matter hid it (hidden), in the dots of its print.

    grain marks dark grain, where art has the tone of the print already and no dots to fit.
    """
    given = art
    ref = np.clip(ref, 0, 255).astype("uint8")
    bare, lettered = shown & ~hidden & ~words, words & ~hidden
    if bare.sum() > 20000:
        tones = print_tones(ref, source, bare)
        art = screen_run.toned(like_print(art.astype("uint8"), source, bare, ref), source, ref, lettered | hidden, tones)
    if grain is not None:
        art = np.where(grain, given, art).astype("uint8")
    out = closing.without_end_matter(source, hidden, art, shown)
    if bare.sum() > 20000:
        filled, _ = screen_run.fill(source, ref, out, hidden & shown, lettered, tones)
        out = filled if grain is None else np.where(grain, out, filled)
    return out


def foreign_dots(page, source, ref, rows, seen):
    """The dots of foreign words which stand on a line of their own, so that no one reads them.

    Three of the same size in a row on bare paper, close to foreign words, where English shows only paper.
    """
    out = np.zeros(page.shape, bool)

    def gone(r):  # A name which is written the same stays as it is, and so do its dots.
        x, y, u, v = (max(0, round(k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        ink = source[y:v, x:u] < 128
        return len(r["text"]) > 2 and ink.any() and (page[y:v, x:u][ink] > 128).mean() > 0.15

    rows = [r for r in rows if gone(r)]
    n, labels, stats, middle = cv2.connectedComponentsWithStats((source < 128).astype("uint8"))
    x, y, w, h, area = stats.T
    small = (w >= 3) & (h >= 3) & (w <= 22) & (h <= 22) & (np.abs(w - h) <= 3) & (area > 0.55 * w * h)
    small[0], dots = False, []
    bare = np.where(qa.grow(small[labels], 2), 255, source)  # The next dot can be very close.
    for k in np.nonzero(small)[0]:
        box = np.s_[max(0, y[k] - 4) : y[k] + h[k] + 4, max(0, x[k] - 4) : x[k] + w[k] + 4]
        own = labels[box] == k
        if (seen[box].all() and ref[box].min() > 215 and bare[box].min() > 200
                and np.abs(page[box].astype("f") - source[box])[own].mean() < 30):
            dots.append(k)
    dots.sort(key=lambda k: (round(middle[k][1] / 8), middle[k][0]))
    for k in dots:
        size = max(w[k], h[k])
        line = [j for j in dots if abs(middle[j][1] - middle[k][1]) < 0.4 * size and abs(w[j] - w[k]) <= 2
                and 0 <= middle[j][0] - middle[k][0] < 8 * size]
        line.sort(key=lambda j: middle[j][0])
        steps = np.diff([middle[j][0] for j in line[:3]])
        if len(line) < 3 or steps.max() > 1.3 * steps.min() or steps.max() > 4 * size:
            continue
        cx, cy = middle[line[1]]
        if any(r["x"] - 0.5 * r["h"] < cx < r["x"] + r["w"] + 0.5 * r["h"] and -2.5 * r["h"] < cy - r["y"] < 3.5 * r["h"]
               for r in rows):
            for j in line[:3]:
                out |= labels == j
    return qa.grow(out, 2) if out.any() else out


def end_words(source, rows, page, story=()):
    """Where foreign closing words stand on a drawing or on black and page still shows them, or None.

    On plain paper they are cleared without a look at any drawing. A notice beside them, such as one about
    a pause, can still stand when they are gone. story are the boxes of the English dialogue.
    """
    marks = [r for r in rows if r["y"] > 0.85 * len(source) and transplant.SRC_END.search(r["text"])]
    if not marks or closing.own_plate(source, rows):
        return None

    def stands(r):
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        if y < 0.85 * len(source) or any(min(u, c) > max(x, a) and min(v, d) > max(y, b) for a, b, c, d in story):
            return False
        return bool(final_check.words(r["text"])) and cv2.absdiff(page[y:v, x:u], source[y:v, x:u]).mean() < 12

    if caption_gone(page, source, rows) and not any(map(stands, rows)):
        return None
    words = np.zeros(source.shape, bool)
    for r in marks:
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        words[y:v, x:u] = True
    h = round(max(r["h"] for r in marks))
    around = qa.grow(words, h) & ~qa.grow(words, round(0.5 * h))  # Beyond the outline of the letters.
    return words if (source[around] > 200).mean() < 0.95 else None


def dark_grain(source, ref, hidden):
    """Where what is hidden stands on dark grain, such as water at night. closing.grainy asks for much stronger grain.

    Only the dark ground around it is asked. Solid black is smooth, and beside line art or a light screen most is light.
    """
    free = ~qa.grow(hidden, 6)
    wide = cv2.GaussianBlur(np.asarray(ref, "f"), (0, 0), 8)
    dark = (free & (wide < 110)).astype("f")
    rough = np.abs(source.astype("f") - cv2.medianBlur(source, 5)) * dark
    # In the middle of a wide gap only the print further away can tell.
    near = lambda what: cv2.blur(what, (81, 81)) + 0.05 * cv2.blur(what, (301, 301))
    share = near(dark) / np.maximum(near(free.astype("f")), 1e-3)
    much = near(rough) / np.maximum(near(dark), 1e-3)
    grain = (share > 0.6) & (much > 5) & (much < 28)  # Rain and dense hatching are drawn, and the enlarged scan has them sharp.
    # Hatched hair and folds have solid black between their strokes. Grain is everywhere.
    solid = (cv2.dilate(source, np.ones((7, 7), "uint8")) < 30) * dark
    # Between white splashes the ground is hard to tell, so a dark area which is mostly grain is all grain.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((hidden & (wide < 110)).astype("uint8"))
    out = np.zeros(hidden.shape, bool)
    for k in range(1, n):
        x, y, w, h, size = (int(c) for c in stats[k])
        box = np.s_[max(0, y - 60) : y + h + 60, max(0, x - 60) : x + w + 60]
        own = labels[box] == k
        if size > 1000 and grain[box][own].mean() > 0.6 and solid[box].sum() < 0.25 * dark[box].sum():
            out[box] |= own
    return out


def with_grain(clean, source, ref, hidden, shown, grain):
    """clean with real print where grain was covered. Neither the soft scan nor the drawing model has any.

    Pieces from places near by which look alike in the scan are joined there. What the scan hides as well
    is looked up by the tone which was drawn.
    """
    import print_quilt

    hole = hidden & grain
    if not hole.any():
        return clean
    away = shown & ~qa.grow(hidden, 6)
    target, known = true_tone(ref, source, away, darkest=0)
    if not known.any():
        return clean
    soft = lambda image: cv2.GaussianBlur(np.asarray(image, "f"), (0, 0), 4)
    wide = soft(ref)
    shades = np.arange(0, 256, 4)
    tones = [np.median(target[known & (np.abs(wide - k) < 4)]) if (known & (np.abs(wide - k) < 4)).any() else k for k in shades]
    drawn = np.interp(soft(clean), np.maximum.accumulate(tones), shades)
    # The drawing model makes plain black out of dark grain. There it is as dark as what is dark around it.
    dark = (away & (wide < 110)).astype("f")
    share = cv2.GaussianBlur(dark, (0, 0), 40)
    around = cv2.GaussianBlur(np.asarray(ref, "f") * dark, (0, 0), 40) / np.maximum(share, 1e-3)
    drawn = np.where((drawn < 110) & (share > 0.02), np.maximum(drawn, around), drawn)
    guide = np.where(shown, ref, drawn).clip(0, 255).astype("uint8")
    bare = away & known & (np.abs(soft(source) - target) < 14)
    bare = cv2.erode(bare.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    out, real = print_quilt.rebuild(source, guide, clean, hole, bare)
    out = np.where(real, out, clean).astype("uint8")
    # No other place has the same specks. There the grain is looked up without them, and they stay as they are.
    calm = cv2.medianBlur(guide, 21)
    marks = qa.grow(cv2.absdiff(guide, calm) > 45, 2)
    more, filled = print_quilt.rebuild(source, calm, out, hole & ~real & ~marks, bare)
    return np.where(filled, more, out).astype("uint8")


def too_pale(page, source, rows, lines, ref, shown):
    """Where the closing words stood if they and the words beside them were painted over much paler than English shows it."""
    marks = [r for r in rows if r["y"] > 0.82 * len(source) and transplant.SRC_END.search(r["text"])]
    if not marks:
        return None
    words, none = np.zeros(source.shape, bool), np.zeros(source.shape, bool)
    for r in marks:
        x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        words[y:v, x:u] = True
    none[0, 0] = True
    plate = closing.plate_lines(source.shape, lines)
    hidden, _ = closing.end_matter(source, none, rows, [r[1] for k, r in enumerate(lines) if k not in plate])
    target, known = true_tone(ref, source, shown & (cv2.absdiff(page, source) < 24), darkest=0)
    here = hidden & known & shown
    here[:20, :20] = False
    if here.sum() < 3000:
        return None
    paler = (cv2.GaussianBlur(page.astype("f"), (0, 0), 4) - target)[here]
    return words if (np.abs(paler) > 12).mean() > 0.4 and paler.mean() > 6 else None


def before_the_end(source, rows, lines, ref, seen, enlarged, page):
    """(the foreign page without its end badge and the words around it, its other rows, where they were), or None.

    English shows the drawing there, except under a small plate of its own.
    """
    badge, plate = transplant.source_badge(source), closing.plate_lines(source.shape, lines)
    only_words = badge is None
    if only_words:
        badge = end_words(source, rows, page, [r[1] for k, r in enumerate(lines) if k not in plate])
    strip = closing.strip_of(ref, lines, 14)
    if badge is None and not closing.own_plate(source, rows):
        badge = too_pale(page, source, rows, lines, ref, seen & ~strip)
    if badge is None:
        return None
    inside = lambda b: strip[max(0, b[1]) : b[3], max(0, b[0]) : b[2]].mean() > 0.5
    hidden, marks = closing.end_matter(source, badge, rows, [
        r[1] for k, r in enumerate(lines) if k not in plate and not inside(r[1])])
    if only_words:
        # The print between the letters is whole, and the fewer pixels are drawn anew the better.
        plain = [r for r in marks if not r.get("piece")]
        letters = closing.lettering(source, plain, np.ones(source.shape, bool))
        if plain:
            letters = closing.whole_letters(source, letters, max(r["h"] for r in plain))
        boxes = np.zeros(source.shape, bool)
        for r in plain:
            x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
            boxes[y:v, x:u] = True
        if (letters & boxes).sum() > 0.6 * boxes.sum():
            hidden = letters
    shown = (cv2.erode(seen.astype("uint8"), np.ones((5, 5), "uint8"), borderValue=1) > 0) & ~strip
    pieces = [r for r in marks if r.get("piece")]
    if pieces:
        # These lie on the drawing beside the foreign effect as well. Where English shows the same, the print is whole.
        soft = [cv2.GaussianBlur(np.clip(k, 0, 255).astype("f"), (0, 0), 2) for k in (source, ref)]
        area = np.zeros(source.shape, bool)
        for r in pieces:
            x, y, u, v = (round(max(0, k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
            area[y:v, x:u] = True
        area = qa.grow(area, 10)
        other = area & shown & qa.grow(np.abs(soft[0] - soft[1]) > 28, 5)
        # A letter of the effect can go on below the English strip.
        ink = (source < 128) & area
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
        there = np.bincount(labels[shown & ink], minlength=n)
        gone = np.bincount(labels[other & ink], minlength=n) > 0.7 * np.maximum(there, 1)
        gone &= np.maximum(stats[:, 2], stats[:, 3]) < 4 * max(r["h"] for r in pieces)  # Outlined letters can hang together.
        gone[0] = False
        # Its last signs can lie wholly under the strip, right behind letters which are gone.
        unseen = (there == 0) & (np.maximum(stats[:, 2], stats[:, 3]) < max(r["h"] for r in pieces))
        unseen[0] = False
        for _ in range(8):
            near = np.zeros(n, bool)
            near[labels[qa.grow(gone[labels], 12) & ink]] = True
            if not (near & unseen & ~gone).any():
                break
            gone |= near & unseen
        hidden = hidden | other | qa.grow(gone[labels], 5)
    # The model makes an even screen out of dark grain, which is not in the print.
    grain = dark_grain(source, ref, hidden)
    drawn = ref if enlarged is None else enlarged
    away = shown & ~qa.grow(hidden, 6)
    if (hidden & shown & grain).any() and away.any():
        # The scan can be darker or lighter than the print, and then what it shows would stand there as a patch.
        target, _ = true_tone(ref, source, away, darkest=0)
        even = np.rint(ref + target - cv2.GaussianBlur(np.asarray(ref, "f"), (0, 0), 4)).clip(0, 255)
        drawn = np.where(grain, even, drawn).astype("uint8")
    grain = grain if grain.any() else None
    clean = without_end_matter(source, drawn, ref, hidden, shown,
                               near_words(source.shape, rows, wide=True) | type_area(source.shape, lines), grain)
    if grain is not None:
        clean = with_grain(clean, source, ref, hidden, shown, grain)
    # A dim speck alone on black is a rest of the words or of the English plate.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((clean > 12).astype("uint8"))
    level = np.zeros(n)
    np.maximum.at(level, labels[hidden], clean[hidden])
    speck = (stats[:, 4] < 40) & (level > 0) & (level < 160)
    speck[0] = False
    clean = np.where(speck[labels] & (cv2.blur((clean > 12).astype("f"), (31, 31)) < 0.05), 0, clean).astype(clean.dtype)
    return clean, [r for r in rows if not any(r is m for m in marks)], hidden


def true_black(page, source):
    """page with full black where a wide area came out as dark grey, if its print has no such grey itself."""
    window = np.ones((9, 9), "uint8")
    dull = lambda image: (cv2.dilate(image, window) < 48) & (cv2.erode(image, window) > 14)
    flat = dull(page)
    if flat.sum() < 150 or dull(source).sum() > 0.02 * flat.sum():
        return page
    return np.where(qa.grow(flat, 6) & (page < 48), 0, page).astype(page.dtype)


def type_area(shape, lines):
    """Where setting these lines may change the page. A change elsewhere is a mistake."""
    near = np.zeros(shape, bool)
    for _, (x, y, u, v), _, h in lines:
        m = round(1.7 * h)
        near[max(0, y - 6) : v + 6, max(0, x - m) : u + m] = True
    return near


def own_print(page, source):
    """Where the page still shows the print of its own edition. However faint that is, it is no soft copy of a scan."""
    return cv2.blur((cv2.absdiff(page, source) > 24).astype("f"), (7, 7)) < 1e-4


def soft_print(source):
    """Whether an edition is printed with soft edges. In crisp ones three eighths of the pixels at an edge are grey, in soft ones half."""
    edge = cv2.morphologyEx(source, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")) > 90
    return bool(edge.sum() > 5000 and ((source > 45) & (source < 210))[edge].mean() > 0.45)


def faint_strokes(page):
    """All but the strokes with a black core. Hard black bits of them would stand out in a soft drawing."""
    return cv2.dilate((page < 70).astype("uint8"), np.ones((7, 7), "uint8")) == 0


def soft_lines(page, enlarged, ref, records, seen, height=110):
    """Lines which could not be set anew and still are a soft copy of the scan, taken from its enlarged version."""
    out, count = page.copy(), 0
    grey = lambda image: float(((image > 45) & (image < 210)).mean())
    for r in records:
        x, y, u, v = (max(0, int(c)) for c in r["box"])
        if r.get("accepted") or not 12 <= v - y <= height or not page[y:v, x:u].size:
            continue
        box = np.s_[max(0, y - 2) : v + 2, max(0, x - 4) : u + 4]
        mine, sharp, want = (cv2.GaussianBlur(i[box].astype("f"), (0, 0), 2) for i in (page, enlarged, ref))
        # Only on paper, where the line is there already and nothing but its sharpness changes.
        if ((want > 200).mean() < 0.35 or not seen[box].all() or np.abs(mine - want).mean() > 14
                or np.abs(mine - sharp).mean() > 14 or grey(page[box]) < grey(enlarged[box]) + 0.04):
            continue
        # Print beside the line, such as dots, stays as it is. The enlarged scan has it paler.
        # A letter which the box cuts has to be seen whole, or it is not put in its place.
        more = max(16, v - y)
        wide = np.s_[max(0, y - more) : v + more, max(0, x - more) : u + more]
        better = page.copy()
        better[wide] = label_type.sharpened_copy(page[wide], enlarged[wide], ref[wide])
        out[box], count = better[box], count + 1
    return out, count


def without_stray(out, before, stray, most=60, share=0.15):
    """Put back a few pixels changed beside the text. More than a few mean that the typesetting went wrong.

    A page full of text over drawings has more of them, so what is few depends on how much was set.
    """
    count = int(stray.sum())
    most = max(most, min(3000, share * int((out != before).sum())))
    if not 0 < count <= most:
        return out, 0
    return np.where(stray, before, out), count


def without_failed(out, before, near, records, reach=6):
    """Give up only the type which left its place, and not all that was done for the page.

    Returns the page, the records in which those lines count as not set, and how many they are.
    """
    changed = out != before
    n, labels = cv2.connectedComponents(qa.grow(changed, reach).astype("uint8"))
    failed = np.zeros(n, bool)
    failed[np.unique(labels[changed & ~near])] = True
    failed[0] = False
    failed = failed[labels]
    rows, count = [], 0
    for r in records:
        x, y, u, v = (max(0, int(k)) for k in r["box"])
        set_here = changed[y:v, x:u]
        if r.get("accepted") and set_here.any() and (failed[y:v, x:u] & set_here).sum() > 0.3 * set_here.sum():
            r, count = dict(r, accepted=False, reason="left its place"), count + 1
        rows.append(r)
    return np.where(failed, before, out), rows, count


def on_black(ref, line):
    """Whether a line is white lettering on solid black. A white keyline does not count."""
    text, (x, y, u, v), poly, height = line
    zone = np.zeros(ref.shape, "uint8")
    cv2.fillConvexPoly(zone, np.asarray(poly, "int32") + np.int32([x, y]), 1)
    zone = zone > 0
    around = qa.grow(zone, 4) & ~zone
    light = float((ref[zone] > 128).mean()) if zone.any() else 0
    if not 0.05 < light < 0.5 or float((ref[around] < 60).mean()) <= 0.85:
        return False
    # Black letters in a white keyline are islands, one for each letter. In white lettering
    # only a few letters such as O enclose a tall piece of black.
    window = np.s_[max(0, y - 4) : v + 4, max(0, x - 4) : u + 4]
    dark = (ref[window] < 128).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    inside = np.bincount(labels[zone[window]], minlength=n) > 0.95 * stats[:, 4]
    tall = inside & (stats[:, 3] > 0.45 * height)
    tall[0] = False
    return tall.sum() < 0.6 * max(1, sum(c.isalnum() for c in text))


def clear_ghosts(out, ref, source, records, before=None):
    """Remove ink which neither the English nor the foreign page has. Returns how much.

    An earlier copy of the lettering can stand a little beside the print. Typeset text covers
    its own line, but the tops of the old letters stay between the lines.
    """
    paper = cv2.erode(ref, np.ones((7, 7), "uint8")) > 240
    # The dots of a pale screen are light as well, but they stand in the foreign print just so.
    free = (cv2.erode(source, np.ones((3, 3), "uint8")) > 200) & (out.astype(int) < source.astype(int) - 12)
    rows = []
    for r in records:
        x, y, u, v = (max(0, k) for k in r["box"])
        # Dots of a screen and grain of paper are small light pieces too. Only blank paper is safe.
        ground = ref[y:v, x:u][~qa.grow(ref[y:v, x:u] < 150, 6)]
        if r["accepted"] and not r.get("white") and ground.size > 100 and np.percentile(ground, 4) > 243:
            rows.append((x, y, u, v))
    # Dialogue stands on nothing but paper there, so foreign letters are no reason to keep ink.
    for x, y, u, v in rows:
        m = round(0.25 * (v - y))
        free[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    ghost = (out < 250) & paper & free
    # Close to the new letters the soft scan is no longer white. There a flat piece counts
    # which touches no letter and which English does not show as dark.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((out < 200).astype("uint8"))
    darkest = np.full(n, 255.0)
    np.minimum.at(darkest, labels.ravel(), ref.ravel())
    light = darkest > 165  # A soft dot of a colon is still darker than that in its middle.
    for x, y, u, v in rows:
        for k in np.unique(labels[y:v, x:u]):
            a, b, w, h = stats[k][:4]
            if k and light[k] and h < 0.2 * (v - y) and a >= x and a + w <= u and b >= y - 8 and b + h <= v + 8:
                sl = np.s_[max(0, b - 2) : b + h + 2, max(0, a - 2) : a + w + 2]
                others = qa.grow((labels[sl] > 0) & (labels[sl] != k), 1)
                ghost[sl] |= qa.grow(labels[sl] == k, 2) & ~others
    if before is not None:
        ghost &= before < 250  # What the typesetter drew itself is no old letter.
    dark = int((out[ghost] < 200).sum())
    out[ghost] = 255
    return dark


def retype_page(typesetter, data, english, words, sources=(), found=(), donors=None, keep_sfx=False, suppressed=(),
                pair=()):
    """Returns (new image or None, report). pair: the English pages which the first pass found on it."""
    image = decode(data)
    page = image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    report = {"size": list(page.shape)}
    if page.shape[0] < 1500:
        return None, dict(report, skipped="small page")
    score, choice = partner(page, english)
    report.update(match=round(score, 3), english=list(choice))
    # Wide pages can also be publisher inserts. A real spread matches its two pages closely, or
    # fits them line by line where the editions crop the drawing differently.
    unsure = page.shape[1] > 1.1 * page.shape[0] and page.shape[0] < 2000 and score < 0.9
    ref, agreement = None, 0.0
    if choice:
        guide = np.hstack([english[i] for i in reversed(choice)])
        ref, warp, agreement = register(page, guide)
    if (ref is None or agreement < 0.8) and pair and tuple(pair) != choice and max(pair) < len(english):
        # An edition which is cropped much higher or lower can look more like another page.
        other = np.hstack([english[i] for i in reversed(pair)])
        better = register(page, other)
        if better[0] is not None and better[2] >= 0.9:
            choice, guide, (ref, warp, agreement) = tuple(pair), other, better
            report["english"] = list(choice)
    if not choice:
        return None, dict(report, skipped="insert" if unsure else "no English page")
    report["registered"] = round(agreement, 3)
    if unsure and (ref is None or agreement < 0.95):
        return None, dict(report, skipped="insert")
    if ref is None or agreement < 0.8:
        return None, dict(report, skipped="not aligned")
    lines, offset = [], 0
    for i in reversed(choice):
        rows = [dict(w, x=w["x"] + offset) for w in words[i]]
        rects = transplant.word_boxes_small(rows, warp)
        for row, rect in zip(rows, rects):
            item = qa.line_box(rect, 1.0, page.shape)
            if item:
                lines.append((row["text"], *item))
        offset += english[i].shape[1]
    lines = margin_repair.tidy_lines(lines, ref)
    enlarged = english_print.laid([english[i] for i in reversed(choice)], warp, page.shape)
    scan = lambda: enlarged if enlarged is not None else sharpened_scan(ref)
    lines += [r for r in margin_repair.unread(ref, lines, margin_repair.glyph_reader(typesetter)) if r[0]]
    original, settled_corner, given = page.copy(), None, page.copy()
    if sources:
        height, width = page.shape
        seen = cv2.warpAffine(np.full(guide.shape, 255, "uint8"), warp, (width, height),
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        titles = [r[1] for r in lines if is_logo(r, typesetter.series)]
        # A word read twice on the strip must not make a hole in it.
        closing_strip = closing.strip_of(ref, lines, 14) & closing.zone(page.shape, lines, 6.5, 3.2)
        same = [i for i, s in enumerate(sources) if s.shape == page.shape]
        if same:
            seen_as = thumb(original)
            own = max(same, key=lambda i: alike(seen_as, thumb(sources[i])))
        ended = before_the_end(sources[own], found[own], lines, ref, seen, enlarged, page) if same and found and not keep_sfx else None
        if ended:
            # From here on the foreign page never had its badge.
            sources, found = list(sources), list(found)
            grain = dark_grain(sources[own], ref, ended[2])
            sources[own], found[own], hidden = ended
            # The first pass often cleared a box a little larger than the words.
            plate = closing.plate_lines(page.shape, lines)
            # A letter which reaches out of the words is still in the foreign print, but not in English.
            untouched = cv2.absdiff(page, sources[own]) < 24
            as_english, _ = true_tone(ref, sources[own], untouched)
            foreign = np.abs(cv2.GaussianBlur(sources[own].astype("f"), (0, 0), 4) - as_english) > 14
            rim = qa.grow(hidden, 24) & ~untouched & ~qa.grow(foreign, 6) & ~type_area(
                page.shape, [r for k, r in enumerate(lines) if k not in plate])
            hidden = hidden | qa.grow(rim, 2) & qa.grow(hidden, 24)
            page = np.where(hidden, sources[own], page)
            original = page.copy()
            report["badge"] = int(hidden.sum())
        art_guide, effects = ref, None
        if keep_sfx and same:
            i = own
            prints = [(d[0], d[1] > 0) for d in donors(sources[i], i)] if donors is not None else []
            tidy = lines
            read = found[i] if found else ()
            original = without_label_scraps(original, sources[i], tidy, suppressed, read, ref)
            page = original.copy()
            art_guide, lines, blank = without_effects(ref, sources[i], original, lines, suppressed, prints)
            # English shows other strokes there, so close to an effect it cannot guide a repair.
            effects = qa.grow(kept_effects(ref, sources[i], original), 14) & ~(
                removed_text(original, sources[i], read, 1) & ~removed_text(original, sources[i], (), 1))
            # Nor is there anything to repair around a name set onto print which had no words.
            free = [r for r in effect_labels(tidy, suppressed) if not any(
                min(r[1][2], w["x"] + w["w"]) > max(r[1][0], w["x"])
                and min(r[1][3], w["y"] + w["h"]) > max(r[1][1], w["y"]) for w in read)]
            effects |= qa.grow(placed_names(ref, sources[i], original, free)[1], 20)
            art_guide = np.where(effects, original, art_guide)
        elif same:
            # The repair follows the tone of its guide, so that has to be the tone of the print.
            untouched = cv2.absdiff(original, sources[own]) < 24
            target, _ = true_tone(ref, sources[own], untouched)
            if ended:  # Dark grain round the closing words was filled in the tone of the print.
                near = qa.grow(grain, 40) & (cv2.GaussianBlur(ref.astype("f"), (0, 0), 8) < 110)
                target = np.where(near, true_tone(ref, sources[own], untouched, darkest=0)[0], target)
            art_guide = np.rint(ref + target - cv2.GaussianBlur(ref.astype("f"), (0, 0), 4)).clip(0, 255).astype(ref.dtype)
        if same and not keep_sfx:
            # The black closing strip of the English page is no art. A repair which follows it draws a bar.
            art_guide = np.where(closing.strip_of(ref, lines), sources[own], art_guide)
        page, art = rebuild_art(page, art_guide, list(sources), lines, cv2.erode(
            seen.astype("uint8"), np.ones((5, 5), "uint8"), borderValue=1) > 0, typesetter.series, donors, None if enlarged is None else (
                # Where English has a label of its own the guide shows the print.
                enlarged, seen & ~qa.grow(cv2.absdiff(art_guide.astype("uint8"), ref.astype("uint8")) > 90, 6)
                if keep_sfx else seen))
        lent = art.pop("lent", None)
        report.update(art)
        if keep_sfx and same and found:
            i = own
            page = np.where(blank, art_guide, page)
            page = keeping(lent, page, without_residue(page, art_guide, original))
            strip = foreign_plate(page.shape, found[i])
            page = np.where(removed_text(original, sources[i], found[i]) & ~strip, page, original)
            page = without_harm(page, original, art_guide, lent)
            page = np.where(effects & ~strip, original, page)
            page = mended_marks(page, art_guide, sources[i], (original, sources[i]), seen, [r[1] for r in lines if final_check.words(r[0])])
            if strip.any() and donors is not None:
                ys, xs = np.nonzero(strip)
                cleaned = closing.without_strip(
                    page, sources[i], (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                    prints,
                    english_drawing(ref, warp, guide.shape[::-1], lines))
                report["strip"] = "kept" if cleaned is None else "removed"
                page = page if cleaned is None else cleaned
            lines = [r for r in lines if not transplant.END_PLATE.search(r[0])]
        elif same and found:
            i = own
            # Only what stood under foreign text needs repair, and only where that is an improvement.
            page = keeping(lent, page, without_residue(page, ref, original))
            near = removed_text(original, sources[i], found[i])
            better = better_drawn(page, original, ref, near)
            page = np.where(near | better, page, original)
            page = np.where(better, page, without_harm(page, original, ref, lent))
            page = mended_marks(page, ref, sources[i], (original, sources[i]), seen,
                                [r[1] for r in lines if final_check.words(r[0])])
            shown = closing.under_caption(sources[i], found[i], donors(sources[i], i), transplant.SRC_END) if donors else None
            if shown:
                page = np.where(shown[1], shown[0], np.where(closing_corner(page.shape, lines), original, page))
                report["closing_print"] = int(shown[1].sum())
            elif not caption_gone(original, sources[i], found[i]):
                report["plate"] = clear_plate(page, ref, found[i], lines, sources[i], cv2.erode(
                    seen.astype("uint8"), np.ones((9, 9), "uint8"), borderValue=1) > 0)
            else:  # What the first pass drew there is final. The repair would follow the plate of the English page.
                page = np.where(closing_corner(page.shape, lines), original, page)
            page = closing.without_effect(page, sources[i], closing.zone(page.shape, lines))
            settled_corner = closing_corner(page.shape, lines)
            page = np.where(settled_corner & ~near_words(page.shape, found[i], wide=True), sources[i], page)
            # Paper on the foreign page and after the first pass: only the frame of the strip could stand there.
            blank = (cv2.erode(sources[i], np.ones((3, 3), "uint8")) > 200) & (original > 200)
            page = np.where(settled_corner & blank, original, page)
            page = without_loose(page, original, settled_corner)
            if shown:
                page, settled_corner = np.where(shown[1], shown[0], page), settled_corner | shown[1]
            else:
                strip = closing.plate_lines(page.shape, lines)
                if strip or any(transplant.SRC_END.search(r["text"]) for r in found[i]):
                    bare = closing.on_even_ground(page, sources[i], found[i], [r[1] for k, r in enumerate(lines) if k not in strip],
                                                  closing.without_strip_of(ref, lines))
                    behind = closing.without_strip_of(ref, lines) != np.clip(ref, 0, 255).astype("uint8")
                    bare = closing.without_traces(bare, sources[i], ref, behind)
                    # Where each edition has its closing words no one shows the drawing, but its lines go on.
                    unseen = qa.grow(cv2.absdiff(bare, sources[i]) > 60, 12) & (settled_corner | behind)
                    bare = closing.joined_lines(bare, unseen)
                    settled_corner = settled_corner | (bare != page)
                    page = bare
            corner = page.copy()
            if report.get("plate"):
                gone = closing.plate_lines(page.shape, lines)
                lines = [r for i, r in enumerate(lines)
                         if i not in gone and not transplant.END_PLATE.search(r[0])]
            # The first pass has removed them on other pages. Then they must not come back either.
            gone = closing.plate_lines(page.shape, lines)
            lines = [r for i, r in enumerate(lines) if i not in gone]
            report["closing"] = "none"
    broken = page
    if sources:
        import page_audit
        page, report["restored"] = restore_lettering(
            page, ref, lines, scan(),
            sources[own] if keep_sfx and same else None, effects, None if keep_sfx else original)
    if sources and same and not keep_sfx:
        bleached = without_bleaching(page, original, ref, sources[own])
        if report.get("plate"):  # What the closing caption covered is no print which faded.
            under = [r for r in found[own] if transplant.SRC_END.search(r["text"])]
            cleared = closing.lettering(sources[own], under, np.ones(page.shape, bool))
            bleached = np.where(cleared, page, bleached)
        page = bleached
        import mixed_art
        read = [(w["x"], w["y"], w["x"] + w["w"], w["y"] + w["h"]) for w in (found[own] if found else ())]
        page, area = mixed_art.with_english_pictures(page, sources[own], ref, seen & ~closing_strip, [r[1] for r in lines] + read, enlarged,
                                                     None if enlarged is None else original, donors is None)
        if area.any():
            report["english_pictures"] = int(area.sum())
    if keep_sfx and sources and effects is not None:
        page, report["torn"] = without_torn_letters(page, sources[own], ref, effects)
    if settled_corner is not None:
        # The English page shows its closing strip there. No later repair may follow it.
        page = np.where(settled_corner | closing_strip, corner, page)
    if sources and same and not keep_sfx and found:
        page = without_foreign_rest(page, sources[own], ref, found[own], settled_corner)
    ref, settled, enlarged = settle(ref, page, lines, enlarged)
    # Only lettering which stands on the page already may be replaced.
    there = [row[4] > 0.8 and standing(ref, page, row[:4]) is not False for row in settled]
    lines = [row[:4] for row, k in zip(settled, there) if k]
    report["absent"] = [row[0] for row, k in zip(settled, there) if not k]
    if keep_sfx and sources and same and found:
        page = without_remains(page, sources[own], [row[1] for row, k in zip(settled, there) if not k], found[own])
    before, out = page.copy(), page.copy()
    # The typesetter knows black ink on white, so white lettering is set on the negative.
    white = [r for r in lines if on_black(ref, r)]
    records = typesetter.apply(ref, out, [r for r in lines if not any(r is w for w in white)],
                               np.ones(page.shape, bool), contours=[],
                               reader=lambda g, l: second_reader.check(g, l, 2))
    covered, traced = getattr(typesetter, "owned", out != before), getattr(typesetter, "traced", None)
    printed = own_print(out, sources[own]) if sources and same else np.zeros(page.shape, bool)
    if printed.any() and soft_print(sources[own]):
        printed |= faint_strokes(out)
    if enlarged is not None and sources:
        known = {(r["text"], *r["box"]) for r in records}
        lifted, report["enlarged_lines"] = soft_lines(out, enlarged, ref, records + [
            dict(box=r[1]) for r in lines if (r[0], *r[1]) not in known and len(re.sub(r"\W", "", r[0])) > 1], seen)
        lifted = np.where(covered | printed, out, lifted)  # Never over a neighbour which was set.
        before = np.where(lifted != out, lifted, before)
        out = lifted
    if white:
        negative = 255 - out
        records += [dict(r, white=True) for r in typesetter.apply(
            255 - ref, negative, white, np.ones(page.shape, bool), contours=[],
            reader=lambda g, l: second_reader.check(g, l, 2))]
        out = 255 - negative
    if sources:
        made, labels = label_type.apply(typesetter, ref, out, enlarged, lines, records, covered, seen, traced)
        made = np.where(printed & ~labels, out, made)
        covered, report["labels"] = covered | labels, sum(r.get("face") == "Label" for r in records)
        # Their keylines and tips reach past the line. The drawing below is replaced on purpose as well.
        before = np.where(made != out, made, before)
        out = made
        if enlarged is not None:
            made, report["enlarged_spots"] = label_type.sharper_lines(out, enlarged, ref, lines, records, covered, seen)
            made = np.where(printed, out, made)
            before, out = np.where(made != out, made, before), made
    out = crisp(out, ref, lines, out != before, sources[own] if sources and same else None)
    if sources and same and not keep_sfx:
        made = smooth_glow(out, ref, titles)
        if titles:  # The final check has to know where greys are meant to be.
            report["titles"] = [[int(k) for k in box] for box in titles]
        before, out = np.where(made != out, made, before), made
    if sources and same:
        import page_audit
        out = with_marks(out, ref, scan(), records)
        # The repair of torn lettering can have replaced an old letter as well.
        out = without_tips(without_tips(out, before, records), original, records)
        out = without_scraps(out, before, broken, ref, records, covered)
    if sources and same:
        i = own
        cleared = out.copy()
        report["ghosts"] = clear_ghosts(cleared, ref, sources[i], records, before)
        # Beyond the English scan the guide is blank, which says nothing about the page.
        out = np.where(seen & ~foreign_plate(page.shape, found[i] if found else ()), cleared, out) if keep_sfx else cleared
        # A tip can stand alone only now that what was beside it is gone.
        out = without_tips(out, original, records)
        before = np.where(out == 255, 255, before)  # Clearing is no stray typesetting.
    if sources and same:
        import title_logo
        out, logo = title_logo.print_shaded(out, ref, sources[own])
        before = np.where(logo, out, before)
        if logo.any():
            report["shaded_logo"] = [int(k) for k in cv2.boundingRect(logo.astype("uint8"))]
    if sources and same and not keep_sfx:
        whole = beyond_english(out, sources[own], seen, found[own] if found else ())
        ends = [r for r in found[own] if transplant.SRC_END.search(r["text"])] if found else []
        for a, b, c, d in notes_beyond(sources[own], seen, found[own] if found else ()):
            if any(min(c, r["x"] + r["w"]) > max(a, r["x"]) and min(d, r["y"] + r["h"]) > max(b, r["y"]) for r in ends) and (
                    (whole[b:d, a:c] < 128).sum() < 0.2 * (sources[own][b:d, a:c] < 128).sum()):
                # Closing words stand on the last drawing and not in a margin. They are gone already, and
                # what is left there are its lines. Where the words cut one, it goes on.
                there = closing.lettering(sources[own], ends, np.ones(whole.shape, bool))
                if there.any() and Path(closing.MODEL).exists():
                    whole = closing.redraw(whole, there)
                continue
            # The accents of a letter can reach past the box. What is part of a drawing goes on outside.
            n, labels, stats, _ = cv2.connectedComponentsWithStats((whole[b:d, a:c] < 200).astype("uint8"))
            touches = ((stats[:, 0] == 0) | (stats[:, 1] == 0) | (stats[:, 0] + stats[:, 2] == c - a)
                       | (stats[:, 1] + stats[:, 3] == d - b)) & (np.maximum(stats[:, 2], stats[:, 3]) > 0.8 * (d - b))
            touches[0] = False
            whole[b:d, a:c][~qa.grow(touches[labels], 3)] = 255
            report["notes"] = report.get("notes", 0) + 1
        cut = cut_words(whole, sources[own], ref, seen, found[own] if found else ())
        if cut.any():
            report["cut_words"] = int(cut.sum())
            whole = np.where(cut, 255, whole).astype(whole.dtype)
        before = np.where(whole != out, whole, before)  # This is no stray typesetting.
        out = whole
    if sources and same:
        made = clean_outlines(out, np.clip(ref, 0, 255).astype("uint8"), sources[own], lines, covered, (
            np.abs(out.astype("f") - sources[own]) < 24) & (out < 250) if keep_sfx else settled_corner)
        made = np.where(seen, made, out)
        before, out = np.where(made != out, made, before), made
    if sources and same and found:
        left = foreign_dots(out, sources[own], np.clip(ref, 0, 255).astype("uint8"), found[own], seen)
        if left.any():
            report["foreign_dots"] = int(left.sum())
            out = np.where(left, 255, out).astype(out.dtype)
            before = np.where(left, out, before)  # This is no stray typesetting.
    if sources and same:
        black = true_black(out, sources[own])
        report["true_black"] = int((black != out).sum())
        before, out = np.where(black != out, black, before), black  # This is no stray typesetting.
    if sources and same and not keep_sfx:
        even = in_right_shade(out, sources[own], np.clip(ref, 0, 255).astype("uint8"), seen & ~closing_strip, [r[1] for r in lines])
        report["right_shade"] = int((even != out).sum())
        before, out = np.where(even != out, even, before), even  # Nor is this.
    near = type_area(page.shape, lines)
    changed = out != before
    out, report["put_back"] = without_stray(out, before, changed & ~near)
    if ((out != before) & ~near).any():
        out, records, report["given_up"] = without_failed(out, before, near, records)
    changed = out != before
    total = out != given
    report.update(
        lines=len(lines), typeset=sum(bool(r["accepted"]) for r in records),
        stray=int((changed & ~near).sum()), changed=int(changed.sum()),
        records=[{k: r.get(k) for k in ("text", "box", "accepted", "family", "face", "score", "reason", "label",
                                        "reading", "glyphs", "second_reader", "white", "neighbour_fit")} | dict(
            decision=(r.get("search") or {}).get("decision")) for r in records])
    if not total.any() or report["stray"]:
        return None, report
    if image.ndim == 2:
        return out, report
    result = image.copy()
    result[..., :3][total] = out[total][:, None]
    return result, report


def chapter_pages(a, skip=()):
    """(number, name, encoded bytes) of the pages to do, their removed effects, and the English pages on them.

    skip are the numbers of those which are known already.
    """
    folder = Path(a.chapter)
    report = folder / (a.ahead or "verification.json")
    rows = json.loads(report.read_text()) if report.is_file() else []
    if a.ahead:
        pages = []
        for row in rows:
            if row["page"] + 1 in skip:
                continue
            file = folder / f"{row['page']:03}.png"
            data = file.read_bytes()
            if hashlib.sha256(data).hexdigest() == row["sha256"]:  # Or it is being changed right now.
                pages.append((row["page"] + 1, file.name, data))
    else:
        rows = [dict(p, page=p["first_output"]) for p in rows["pages"]] if rows else []
        pages = [(n, *page) for n, page in enumerate(load(folder), 1)]
    return ([p for p in pages if not a.pages or p[0] in a.pages],
            {r["page"]: r.get("suppressed_labels") or [] for r in rows} if a.keep_sfx else {},
            {r["page"]: r.get("english") or () for r in rows})


def title_pages(chapter):
    """The pages with just the title, which the first pass took from the source edition as they are."""
    report = Path(chapter) / "verification.json"
    rows = json.loads(report.read_text())["pages"] if report.is_file() else []
    return {p["first_output"] + 1 for p in rows if p.get("shared_title")}


def digest(number, data, effects, keep_sfx):
    """What the result of a page depends on, apart from what is the same for the whole chapter."""
    return hashlib.sha256(json.dumps([number, hashlib.sha256(data).hexdigest(), list(effects), keep_sfx]).encode()).hexdigest()


def collect(out, reports):
    (out / "retype.json").write_text(json.dumps(reports, indent=1, ensure_ascii=False))


def look_for_voices(a, out, reports, done, argv):
    """Look for lines in a font this series did not have before. The pages with them are done once more."""
    if not a.resume or a.voices_later or os.environ.get("MT_VOICES_KNOWN"):
        return
    look = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("new_voices.py")), a.english, str(out),
                           a.font_inventory, "--series", a.series, "--workers", str(max(1, a.workers))],
                          capture_output=True, text=True, check=False)
    found = json.loads(look.stdout.strip().splitlines()[-1]) if look.returncode == 0 and look.stdout.strip() else []
    if look.returncode:
        print("no look for new voices:", (look.stderr.strip().splitlines() or ["?"])[-1][:200], flush=True)
    if found:
        print("new voices:", ", ".join(found), flush=True)
        for r in reports:
            if any(not k["accepted"] for k in r.get("records", [])):
                done(r["page"]).unlink(missing_ok=True)
        again = [str(k) for k in (sys.argv[1:] if argv is None else argv)]
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), *again], check=True,
                       env=dict(os.environ, MT_VOICES_KNOWN="1"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("english")
    ap.add_argument("chapter", help="finished chapter, CBZ or folder")
    ap.add_argument("output", help="new folder for the pages and report")
    ap.add_argument("--source", help="folder of the sharp foreign pages, to rebuild art under their text")
    ap.add_argument("--keep-sfx", action="store_true",
                    help="the chapter keeps the sound effects of --source, so do not add the English ones")
    ap.add_argument("--donor", action="append", default=[], metavar="DIR",
                    help="another language edition with --source (repeatable): shows art which the source covers")
    ap.add_argument("--series", required=True)
    ap.add_argument("--vector-fonts", required=True)
    ap.add_argument("--type-model", required=True)
    ap.add_argument("--font-inventory", required=True)
    ap.add_argument("--pages", type=int, nargs="*", help="only these page numbers, from 1")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run in the same folder")
    ap.add_argument("--workers", type=int, default=1, help="pages done at once, with --resume (about 1.5 GB of memory each)")
    ap.add_argument("--ahead", nargs="?", const="ahead.json", metavar="FILE",
                    help="only the pages which this file of the chapter names, while others are still being checked or made")
    ap.add_argument("--claims", metavar="DIR", help="with --ahead: where several of these runs agree on who does which page")
    ap.add_argument("--joining", action="store_true", help="with --claims: another run has begun before")
    ap.add_argument("--voices-later", action="store_true", help="the caller looks for new fonts itself, with new_voices.py")
    a = ap.parse_args(argv)
    if (a.workers > 1 or a.ahead) and not a.resume:
        ap.error("--workers and --ahead need --resume")

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=a.resume)
    pages, effects, readers = chapter_pages(a)
    titles = title_pages(a.chapter)
    done = lambda number: out / f"{number - 1:03}.json"
    digests = {n: digest(n, data, effects.get(n - 1, ()), a.keep_sfx) for n, _, data in pages}
    # The first pass may still be making pages, and names each as soon as it is done.
    growing = a.ahead == "ahead.json" and a.workers > 1
    all_named = lambda: (Path(a.chapter) / "ahead.all").exists()
    if a.resume and not (growing and not all_named()):
        for n in digests:
            if done(n).exists() and json.loads(done(n).read_text()).get("input") != digests[n]:
                done(n).unlink()  # It was made from another page.
        if all(done(n).exists() for n in digests):
            if not a.ahead:
                reports = [json.loads(done(n).read_text()) for n in digests]
                collect(out, reports)
                look_for_voices(a, out, reports, done, argv)
            return
    import vector_type

    folder = Path(a.english)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGES)
    english = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths]
    found = transplant.EnglishWords(paths)
    enlarger = None
    if (not growing or all_named()) and not a.joining:
        # Start one single GPU enlarger for the whole chapter (overlaps with model/image loading).
        enlarger = english_print.start_prepare(paths)
    found = found.result()
    if found is None:
        sys.exit("English OCR failed")
    words = [found.get(p, []) for p in paths]
    typesetter = vector_type.Typesetter(a.vector_fonts, a.type_model, series=a.series,
                                        inventory=a.font_inventory, device="cpu")
    sources, rows = [], []
    # Several repairs of a page ask for its other editions, one page after the other.
    editions = transplant.Donors(a.donor) if a.donor else None
    laid = functools.lru_cache(maxsize=1)(lambda i: editions.for_page(sources[i], i))
    donors = (lambda source, i: laid(i)) if editions else None
    if editions:
        editions.measure([(s, i) for i, s in enumerate(sources)])
    if a.source:
        files = sorted(p for p in Path(a.source).iterdir() if p.suffix.lower() in IMAGES)
        sources = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]
        read = transplant.foreign_words(files)[0] or {}
        rows = [read.get(p, []) for p in files]
    busy = {k + 1: sum(len(words[i]) for i in read if i < len(words)) for k, read in readers.items()}

    def named(claims):
        """The pages of a first pass which is not over yet, each as soon as it is made."""
        known, folder = {}, Path(a.chapter)
        while True:
            last, checked = all_named(), (folder / "verification.json").exists()
            fresh = chapter_pages(a, skip=known)
            effects.update(fresh[1])
            readers.update(fresh[2])
            for page in fresh[0]:
                number = page[0]
                known[number] = page
                busy[number] = sum(len(words[i]) for i in readers.get(number - 1, ()) if i < len(words))
                digests[number] = digest(number, page[2], effects.get(number - 1, ()), a.keep_sfx)
            unsure = {r["page"] + 1 for r in json.loads((folder / a.ahead).read_text()) if r.get("unsure")}
            left = sorted((n for n in known if not (Path(claims) / str(n)).exists()), key=lambda n: (n in unsure, -busy[n]))
            if left and left[0] in unsure and not checked:
                time.sleep(0.3)  # Nothing else is left. The first pass will have looked at it once more in a moment.
            elif left:
                if claimed(claims, left[0]):
                    if (folder / known[left[0]][1]).read_bytes() != known[left[0]][2]:
                        continue  # It was changed since. Whoever began this run has that seen to.
                    if done(left[0]).exists() and json.loads(done(left[0]).read_text()).get("input") != digests[left[0]]:
                        done(left[0]).unlink()
                    if readers.get(left[0] - 1):
                        english_print.await_pages({paths[i]: english[i] for i in readers[left[0] - 1] if i < len(paths)})
                    yield known[left[0]]
            elif last:
                return
            else:
                time.sleep(0.3)

    def own(claims):
        if growing:
            yield from named(claims)
            return
        # A page full of words takes longest. Begun last, it would keep everybody waiting.
        for number in turns(claims, sorted((p[0] for p in pages), key=lambda n: -busy.get(n, 0))):
            yield next(p for p in pages if p[0] == number)

    def work(claims=None):
        """The reports of all pages. With claims, only do pages which no other process does."""
        reports = []
        for number, name, data in own(claims) if claims else pages:
            if a.resume and done(number).exists():
                reports.append(json.loads(done(number).read_text()))
                continue
            if not growing:
                if readers.get(number - 1):
                    english_print.await_pages({paths[i]: english[i] for i in readers[number - 1] if i < len(paths)})
                else:
                    english_print.await_pages(dict(zip(paths, english)))
            begun = time.process_time()
            image, report = (None, {}) if number in titles else retype_page(
                typesetter, data, english, words, sources, rows, donors, a.keep_sfx,
                effects.get(number - 1, ()), readers.get(number - 1, ()))
            target = out / f"{number - 1:03}{'.png' if image is not None else Path(name).suffix}"
            if image is None:
                # Not one byte of an unchanged page may differ.
                target.write_bytes(data)
            elif not cv2.imwrite(str(target), image):
                sys.exit(f"could not write {target}")
            reports.append(dict(report, page=number, source=name, retyped=image is not None,
                                input=digests[number]))
            if a.resume:
                part = done(number).with_suffix(".part")  # A stopped process must not leave half a report.
                part.write_text(json.dumps(reports[-1], ensure_ascii=False))
                os.replace(part, done(number))
            print(f"page {number}: {report.get('typeset', 0)}/{report.get('lines', 0)}",
                  report.get("skipped", ""), "rebuilt", report.get("rebuilt", 0), f"{time.process_time() - begun:.0f} s", flush=True)
            tidy()
        return reports

    try:
        if a.workers > 1:
            if typesetter.search:
                typesetter.search.warm()
            # The check reads every finished page. Its text can be fetched meanwhile.
            numbers = range(1, len(sources) + len(english) + 1) if growing else [number for number, *_ in pages]
            made = {out / f"{number - 1:03}.png": out / f"{number - 1:03}.json" for number in numbers}
            with Ahead(transplant.read_ahead, made if transplant.LENS_CACHE and not a.joining else (),
                       lambda p: made[p].exists() and p.exists()) as ahead:
                share_pages(work, a.workers, out, ahead=ahead, claims=a.claims)
            if growing:
                return
        reports = work()  # What a stopped worker left undone is made up here.
        if a.ahead:
            return
        collect(out, reports)
        look_for_voices(a, out, reports, done, argv)
    finally:
        if enlarger is not None:
            if enlarger.wait():
                enlarger.said.seek(0)
                print("English is not enlarged:", (enlarger.said.read().strip().splitlines() or ["unknown"])[-1][:200], flush=True)


if __name__ == "__main__":
    main()
