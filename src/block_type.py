"""Retype whole dialogue blocks whose letters cannot be separated in the scan.

The other recovery passes need one connected component per printed letter. Small or
touching lettering never gives them that, and used to stay a scan. Here each word is
fitted as a unit, and one face must explain every line of the block together.
"""

from collections import OrderedDict
import gzip
import copy
import re
from functools import lru_cache, partial
from pathlib import Path

import cv2
import numpy as np

import bounded_fit
import native
import visual_qa as qa
from dialogue_type import horizontal
from vector_type import cosine, partial_word

PAD = 24
FIT_TEXT = re.compile(r"[A-Za-z0-9 .,'!?():;\"/*-]+")


def clean_text(text):
    return " ".join(
        text.translate(
            str.maketrans({"’": "'", "‘": "'", "…": "...", "‑": "-", "‐": "-", "–": "-", "—": "-", "“": '"', "”": '"'})
        ).split()
    )


@lru_cache(maxsize=4096)
def outline(fonts, face, ch):
    """Signed distance to one glyph's outline, in font raster units."""
    a, x, y, advance = fonts.glyph(face, ch)
    m = (np.pad(a, PAD) >= 128).astype("uint8")
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - m, cv2.DIST_L2, 5
    )
    # A space has no ink, so its distances would be unbounded.
    return d.clip(-99, 99), x - PAD, y - PAD, advance, a.shape


_DT_CACHE = OrderedDict()
_DT_CACHE_LIMIT = 4096


def _signed_field(mask_u8):
    """Cached exact signed distance transform of a padded uint8 0/1 mask."""
    key = (mask_u8.shape, mask_u8.tobytes())
    hit = _DT_CACHE.get(key)
    if hit is not None:
        _DT_CACHE.move_to_end(key)
        return hit
    m = cv2.copyMakeBorder(mask_u8, *[PAD] * 4, cv2.BORDER_CONSTANT, value=0)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    d -= cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    d = d.clip(-99, 99)
    _DT_CACHE[key] = d
    if len(_DT_CACHE) > _DT_CACHE_LIMIT:
        _DT_CACHE.popitem(last=False)
    return d


@lru_cache(maxsize=4096)
def _char_island(fonts, face, ch):
    """Standalone (a >= 96) component info for one char: (single_ok, gx, gy, aw, ah, bx, by, bw, bh, field, adv)."""
    a, gx, gy, adv = fonts.glyph(face, ch)
    if not a.size:
        return (False, gx, gy, 0, 0, 0, 0, 0, 0, None, adv)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((a >= 96).astype("uint8"))
    ids = [k for k in range(1, n) if stats[k, 4] > 12]
    if len(ids) != 1:
        return (False, gx, gy, a.shape[1], a.shape[0], 0, 0, 0, 0, None, adv)
    k = ids[0]
    l, t, w, h = map(int, stats[k][:4])
    tile = np.where(labels[t : t + h, l : l + w] == k, a[t : t + h, l : l + w], 0)
    field = _signed_field((tile >= 128).astype("uint8"))
    return (True, gx, gy, a.shape[1], a.shape[0], l, t, w, h, field, adv)


def cut_word(fonts, face, text):
    """The letters of a shaped word in their order: one function for each, which measures it."""
    if len(text) < 2 or " " in text or set(text) & set("!?:;%\"ij") - (
        {"i"} if plain_i(fonts, face) else set()
    ):
        return None
    if fonts.plain[face] and text.isascii():
        # Fast exact path: when adjacent plain-font glyphs have disjoint raw bitmaps and at
        # least a 1px gap between their >=96 ink boxes, connected components cannot merge or blend.
        p64 = 0
        prev_raw_x1 = -(1 << 30)
        prev_ink_x1 = -(1 << 30)
        prev_cx = -1e18
        fast = []
        ok = True
        for ch in text:
            single, gx, gy, aw, ah, l, t, w, h, field, adv = _char_island(fonts, face, ch)
            if not single:
                ok = False
                break
            px = ((p64 + 32) >> 6) + gx
            # Require zero bitmap overlap (so MULDIV255 never blends pixels) and >=1 empty col gap
            # (so 8-connected components never touch) and strictly increasing x-centres.
            ink_x0 = px + l
            cx = ink_x0 + w * 0.5
            if px < prev_raw_x1 or ink_x0 <= prev_ink_x1 or cx < prev_cx:
                ok = False
                break
            prev_raw_x1 = px + aw
            prev_ink_x1 = ink_x0 + w
            prev_cx = cx
            fast.append((field, float(px + l - PAD), float(gy + t - PAD)))
            p64 += round(adv * 64)
        if ok:
            return [partial(lambda res=item: res) for item in fast]
        a, x, y, _ = fonts._plain_word(face, text)
        if a is None:
            return None
    else:
        a, x, y, _ = fonts.glyph_mask(face, text)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((a >= 96).astype("uint8"))
    ids = [k for k in range(1, n) if stats[k, 4] > 12]
    if len(ids) != len(text):
        return None

    def measured(k):
        l, t, w, h = stats[k][:4]
        tile = np.where(labels[t : t + h, l : l + w] == k, a[t : t + h, l : l + w], 0)
        return _signed_field((tile >= 128).astype("uint8")), float(x + l - PAD), float(y + t - PAD)

    return [partial(measured, k) for k in sorted(ids, key=lambda k: stats[k, 0] + stats[k, 2] / 2)]


@lru_cache(maxsize=2048)
def shaped_parts(fonts, face, text):
    """Split a shaped word into letters, so contextual alternates survive.

    Only possible when every character prints as one separate island.
    """
    letters = cut_word(fonts, face, text)
    return letters and [measured() for measured in letters]


@lru_cache(maxsize=16384)
def contextual(fonts, face, before, ch, after):
    """One letter as the font draws it between these neighbours."""
    before, after = (c if c.isalpha() else "" for c in (before, after))
    for l, n in ((before, after), ("N" if before else "", "N" if after else "")):
        context = l + ch + n
        letters = cut_word(fonts, face, context)
        if letters:
            field, x, y = letters[len(l)]()
            # A lone I can be wider than the I inside a word.
            return field, x - (fonts.getlength(face, l + "N") - fonts.getlength(face, "N") if l else 0), y
    return None


def remembered(fonts, key, look):
    """What look() finds in these fonts, from the disk if it was looked at before."""
    keep = getattr(fonts, "remembered", None)
    return keep(key, look) if keep else look()


LONE_I = "\ue049"  # An I in the form which the font only gives a lone one, with its bars, inside a word.
_WORD_CACHE = OrderedDict()
_WORD_CACHE_LIMIT = 2048


@lru_cache(maxsize=1024)
def _cap_height(fonts, face):
    """Cap height of 'E' in font raster units, cached per (fonts, face)."""
    return -Word(fonts, face, "E").top


class Word:
    """Glyph outlines on a common baseline. The origin is the left end of the baseline."""

    def __init__(self, fonts, face, text):
        marked, text = text, text.replace(LONE_I, "I")
        self.fonts, self.face, self.text, self.marked = fonts, face, text, marked
        has_lone = LONE_I in marked
        key = (fonts, face, id(fonts.faces[face]), marked)
        if not has_lone:
            cached = _WORD_CACHE.get(key)
            if cached is not None:
                _WORD_CACHE.move_to_end(key)
                self.parts, self.pens, self.advance, self.left, self.right, self.top, self.bottom, self._gbox = cached
                self.glyphs = self._gbox[0]
                return
        self.glyphs = None
        shaped = shaped_parts(fonts, face, text)
        if shaped:
            self.parts = shaped
            self.pens = []
            pen = fonts.getlength(face, text) if text else 0.0
        else:
            self.parts, self.pens = [], []
            pen = 0.0
            for i, ch in enumerate(text):
                field, x, y, advance, _ = outline(fonts, face, ch)
                if i and ch in "!?" and text[i - 1] in "!?":
                    # A font can draw !! as one form, closer than two single marks. The room before the
                    # second one only shows once it is there.
                    pen = fonts.getlength(face, text[: i + 1]) - fonts.getlength(face, ch)
                # Kerning comes from the shaped prefix, not from isolated advances.
                self.parts.append((field, pen + x, y))
                self.pens.append(pen)
                pen = fonts.getlength(face, text[: i + 1])
            core = re.search(r"[A-Za-z](?:.*[A-Za-z])?", text)
            if core and core[0] != text and (inner := shaped_parts(fonts, face, core[0])):
                # Marks like ! have two islands, but must not cost the letters
                # between them their contextual shapes.
                start = fonts.getlength(face, text[: core.start()])
                self.parts[core.start() : core.end()] = [(f, x + start, y) for f, x, y in inner]
            elif len(text) > 1:
                # Touching letters cannot be cut from the whole word. Take each one
                # from a short context, which selects the same alternate shape.
                n_len = fonts.getlength(face, "N")
                for i, ch in enumerate(text):
                    if i and text[i - 1].isalpha() and ch.isalpha():
                        # Measure the prefix inside a word. Its last letter can
                        # have another width when nothing follows.
                        self.pens[i] = fonts.getlength(face, text[:i] + "N") - n_len
                    part = ch.isalpha() and contextual(
                        fonts, face, text[i - 1 : i] if i else "", ch, text[i + 1 : i + 2])
                    if part:
                        self.parts[i] = part[0], part[1] + self.pens[i], part[2]
        if has_lone:
            for i in (i for i, c in enumerate(marked) if c == LONE_I):
                field, x, y, advance, _ = outline(fonts, face, "I")
                old, left, _ = self.parts[i]
                wider = field.shape[1] - old.shape[1]
                self.parts[i] = field, left, y
                self.parts[i + 1 :] = [(f, at + wider, down) for f, at, down in self.parts[i + 1 :]]
                pen += wider
            # Match original shaped_parts list mutation so subsequent Word(fonts, face, text) rebuilds from it.
            _WORD_CACHE.pop((fonts, face, id(fonts.faces[face]), text), None)
        self.advance = pen
        self.left = min(x for _, x, _ in self.parts) + PAD
        self.right = max(x + f.shape[1] for f, x, _ in self.parts) - PAD
        self.top = min(y for _, _, y in self.parts) + PAD
        self.bottom = max(y + len(f) for f, _, y in self.parts) - PAD
        self._gbox = [None]
        if not has_lone:
            _WORD_CACHE[key] = (self.parts, self.pens, self.advance, self.left, self.right, self.top, self.bottom, self._gbox)
            if len(_WORD_CACHE) > _WORD_CACHE_LIMIT:
                _WORD_CACHE.popitem(last=False)

    def prepared(self):
        """The same letters for the compiled drawing."""
        if self.glyphs is None or self.glyphs.parts is not self.parts:
            self.glyphs = native.Glyphs(self.parts)
            if hasattr(self, "_gbox") and self._gbox[0] is None and self.glyphs.parts is self.parts:
                self._gbox[0] = self.glyphs
        return self.glyphs

    def draw(self, p, shape, shifts=None, scale=2, only=None, window=None):
        """p holds x, y, x scale, y scale, slant, extra weight and baseline slope.

        window (top, left, bottom, right) limits the drawing to a part of the picture.
        """
        if native.library():
            return self.prepared().draw(p, shape, shifts, scale, only, window, PAD)
        x, y, wide, high, skew, weight, slope = p
        out = np.zeros((shape[0] * scale, shape[1] * scale), "f")
        for i, (field, left, top) in enumerate(self.parts):
            if only is not None and i != only:
                continue
            dx, dy, stretch, rise = (0, 0, 1, 1) if shifts is None else shifts[i]
            # Stretch a letter about its centre, without moving its neighbours.
            sx = wide * stretch
            dx += wide * (1 - stretch) * (left + field.shape[1] / 2)
            sy = high * rise
            dy += high * (1 - rise) * (top + len(field) / 2)
            a = x + dx + sx * left - skew * sy * top
            b = y + dy + sy * top + slope * sx * left
            h, w = field.shape
            lo = min(a, a - skew * sy * h)
            hi = max(a, a - skew * sy * h) + sx * w
            l, r = int(max(0, np.floor(lo))), int(min(shape[1], np.ceil(hi)))
            t = int(max(0, np.floor(min(b, b + slope * sx * w))))
            d = int(min(shape[0], np.ceil(max(b, b + slope * sx * w) + sy * h)))
            if r <= l or d <= t:
                continue
            mat = np.float32([[sx, -skew * sy, a - l], [slope * sx, sy, b - t]]) * scale
            mat[:, 2] += (scale - 1) / 2
            tile = cv2.warpAffine(
                field, mat, ((r - l) * scale, (d - t) * scale), borderValue=-99
            )
            cover = np.clip((tile * min(sx, sy) + weight) * scale + 0.5, 0, 1)
            view = out[t * scale : d * scale, l * scale : r * scale]
            np.maximum(view, cover, out=view)
        out = cv2.resize(out, shape[::-1], interpolation=cv2.INTER_AREA)
        return out if window is None else out[window[0] : window[2], window[1] : window[3]]


def barred(word):
    """The word with the lone form of its first I, which many comics fonts draw with bars.

    Letterers also use it to start a name. The font itself only sets it on its own.
    """
    if len(word.text) < 2 or word.text[0] not in "Ii" or not word.text[1].isalpha():
        return None
    field, x, y, _, _ = outline(word.fonts, word.face, "I")
    old, left, _ = word.parts[0]
    if field.shape[1] - 2 * PAD < 1.5 * (old.shape[1] - 2 * PAD):
        return None
    other = copy.copy(word)
    # Both forms end at the same distance from the next letter.
    other.parts = [(field, left + old.shape[1] - field.shape[1], y), *word.parts[1:]]
    other.left = min(q for _, q, _ in other.parts) + PAD
    other.lone_i = True
    return other


def revised(word, text):
    """The same word with other letters, keeping the lone form of its first I."""
    other = Word(word.fonts, word.face, text)
    return (barred(other) or other) if getattr(word, "lone_i", False) else other


def blurred(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), max(0.3, float(sigma)))


STEPS = np.array([0.1, 0.1, 0.002, 0.002, 0.02, 0.06, 0.01, 0.06])


def refine(word, target, start, sigma, room, scale=2, rounds=2):
    """Register one word against the blurred English print, scan blur included."""
    p = np.array([*start, sigma], "f8")
    low, high = p - room, p + room
    low[2:4] = np.maximum(low[2:4], 0.4 * p[2:4])
    low[-1], high[-1] = max(0.45, low[-1]), min(2.2, high[-1])
    p = np.clip(p, low + 1e-6, high - 1e-6)
    final = scale
    for turn in range(rounds):
        # Approach on a coarse raster, finish on the precise one.
        scale = final if turn == rounds - 1 else 1
        # Compare inside the white keyline. Art beyond it is not evidence.
        drawn = word.draw(p[:7], target.shape, scale=scale)
        dilated = cv2.dilate(drawn, np.ones((9, 9), "uint8")) > 0.3
        y, x = np.where(dilated)
        if not len(y):
            return None
        sl = np.s_[max(0, y.min()) : y.max() + 1, max(0, x.min()) : x.max() + 1]
        window = [int(k) for k in (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop)]
        near = dilated[sl]
        want = target[sl][near]

        if native.library():
            look = native.Look(word.prepared(), target.shape, scale, window, near, want, PAD)
            p = bounded_fit.solve(
                look.error, p, None, low, high, scale=STEPS * 8, f_scale=0.2,
                most=10 if scale > 1 else 5,
                slopes=lambda q, f, look=look: look.slopes(q, f, STEPS, 0.2),
            )
            continue

        last = [None, None]

        def shape(q):
            # A step in blur alone keeps the drawing, and the solver asks twice for each point.
            key = q[:7].tobytes()
            if last[0] != key:
                last[:] = key, word.draw(q[:7], target.shape, scale=scale, window=window)
            return last[1]

        def error(q):
            return blurred(shape(q), q[7])[near] - want

        def jacobian(q):
            base = error(q)
            columns = [(error(q + s) - base) / d for s, d in reversed(list(zip(np.diag(STEPS), STEPS)))]
            return np.stack(columns[::-1], 1)

        p = bounded_fit.solve(error, p, jacobian, low, high, scale=STEPS * 8, f_scale=0.2,
                              most=10 if scale > 1 else 5)
    return p


def agreement(cover, target, sigma):
    score = native.agreement_f32(cover, target, sigma)
    if score is not None:
        return score
    near = cv2.dilate(cover, np.ones((9, 9), "uint8")) > 0.3
    return cosine(blurred(cover, sigma)[near], target[near])


def ink_box(guide, poly, height, mixed=False):
    """Bound the row of letters, ignoring art which crosses the OCR polygon.

    The top is the ascender line for mixed case and the cap line for capitals.
    """
    mask = np.zeros_like(guide)
    cv2.fillConvexPoly(mask, np.asarray(poly, "int32"), 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 140).astype("uint8"))
    x, y, w, h, area = stats.T
    inside = np.bincount(labels[mask > 0], minlength=n)
    ok = (inside > 0.7 * area) & (h > 0.3 * height) & (h < 1.5 * height)
    ok &= (x > 0) & (y > 0) & (x + w < guide.shape[1]) & (y + h < len(guide))
    ok[0] = False
    if not ok.any():
        return
    cap = np.median(h[ok])
    base = np.median((y + h)[ok])
    drop = y + h - base
    ok &= (h < 1.7 * cap) & (drop > -0.4 * cap) & (drop < (0.75 if mixed else 0.4) * cap)
    ok &= h > 0.62 * cap
    if not ok.any():
        return
    if mixed:
        # The dot of an i can be the highest point of a word.
        tops = [y[ok].min()]
        for k in np.flatnonzero(ok & (w < 0.5 * cap)):
            above = (inside > 0.7 * area) & (area >= 4) & (np.maximum(w, h) < 0.45 * cap)
            above &= abs(x + w / 2 - x[k] - w[k] / 2) < 0.16 * cap
            above &= (y + h <= y[k]) & (y + h > y[k] - 0.45 * cap)
            above[0] = False
            if above.sum() == 1:
                tops.append(y[above][0])
        return x[ok].min(), min(tops), (x + w)[ok].max(), base
    return x[ok].min(), base - cap, (x + w)[ok].max(), base


def lettering_only(guide, poly):
    """Ink of the line itself. Art outside its white keyline becomes paper."""
    mask = np.zeros_like(guide)
    cv2.fillConvexPoly(mask, np.asarray(poly, "int32"), 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 150).astype("uint8"))
    x, y, w, h, area = stats.T
    inside = np.bincount(labels[mask > 0], minlength=n)
    art = (inside < 0.6 * area) | (x == 0) | (y == 0)
    art |= (x + w >= guide.shape[1]) | (y + h >= len(guide))
    art[0] = False
    other = qa.grow(art[labels], 2) & ~qa.grow(~art[labels] & (labels > 0), 1)
    return np.where(other, 0, 255 - guide.astype("f")) / 255


@lru_cache(maxsize=1024)
def plain_i(fonts, face):
    """Whether the i slot holds a capital without serifs, not a dotted letter."""
    if not {"i", "I"} <= fonts.chars[face]:
        return False

    def look():
        a, b = fonts.glyph(face, "i")[0], fonts.glyph(face, "I")[0]
        parts = cv2.connectedComponents((a >= 128).astype("uint8"))[0] - 1
        return bool(parts == 1 and 0.82 < len(a) / max(1, len(b)) < 1.22)
    return remembered(fonts, "plain i", look)


@lru_cache(maxsize=1024)
def second_capitals(fonts, face):
    """Whether the small letters are a second set of capitals, not true small ones.

    True small letters stand at .83 of the capitals or lower, in 184 faces, second capitals at .96.
    """
    def look():
        both = [c for c in "ACEMNORSUVWXZ" if {c, c.lower()} <= fonts.chars[face]]
        rise = [cv2.boundingRect(fonts.glyph(face, c.lower())[0])[3] / max(1, cv2.boundingRect(fonts.glyph(face, c)[0])[3])
                for c in both]
        return bool(not rise or float(np.median(rise)) > 0.9)
    return remembered(fonts, "second capitals", look)


INNER_I = re.compile(r"(?<=[A-Za-z])I|I(?=[A-Za-z])")


def forms(fonts, face, text):
    """Comics faces often hold a second set of capitals in the lowercase slots."""
    if text.upper() != text:
        # Narration is set with typographic marks. OCR reports plain ones.
        if "’" in fonts.chars[face]:
            text = text.replace("'", "’")
        if text.count('"') and {"“", "”"} <= fonts.chars[face]:
            text = re.sub(r'(^|(?<=[ (]))"', "“", text).replace('"', "”")
        dashes = [d + text[1:] for d in "—–" if text[0] == "-" and d in fonts.chars[face]]
        return [t for t in [text, *dashes] if set(t) <= fonts.chars[face] | {" "}]
    if '"' in text and {"“", "”"} <= fonts.chars[face]:
        # Opening and closing quotes lean in opposite directions.
        text = re.sub(r'(^|(?<=[ (]))"', "“", text).replace('"', "”")
    if "’" in fonts.chars[face]:
        # Printed apostrophes are the slanted ones. OCR cannot tell.
        text = text.replace("'", "’")
    # Only a lone I has its bars. Letterers never put that form inside a word.
    inner = (lambda t: INNER_I.sub("i", t)) if plain_i(fonts, face) else str
    options = [inner(text)]
    if second_capitals(fonts, face):
        options.append(inner("".join(c if c == "I" else c.lower() for c in text)))
    if "'" in text and "’" in fonts.chars[face]:
        options.append(inner(text.replace("'", "’")))
    return [t for t in dict.fromkeys(options) if set(t) <= fonts.chars[face] | {" "}]


def _glance_level(box, target, slope=0.0):
    """Precompute the levelled reference crop and its squared norm for glance()."""
    x0, top, x1, base = box
    x0, x1 = int(x0), int(x1)
    t, b = max(0, round(top)), min(len(target), round(base) + 1)
    if slope == 0.0:
        level = np.ascontiguousarray(target[t:b, x0:x1], dtype="f4")
    else:
        # Follow the baseline so a tilted line compares like a level one.
        shear = np.float32([[1, 0, 0], [slope, 1, -slope * (x0 + x1) / 2]])
        level = np.ascontiguousarray(
            cv2.warpAffine(target.astype("f"), shear, target.shape[::-1],
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[t:b, x0:x1],
            dtype="f4",
        )
    if min(level.shape) < 5:
        return None
    return level, float(np.sum(level * level)), x1 - x0, max(1, b - t)


def glance(fonts, face, text, guide, box, target, slope=0.0, *, prepared_level=None):
    """A cheap template score, used only to shorten the list of faces."""
    prep = _glance_level(box, target, slope) if prepared_level is None else prepared_level
    if prep is None:
        return
    level, level_norm, bw, bh = prep
    dst_h, dst_w = level.shape
    core = text.strip(".,!?-' ") or text
    best = None
    for form in forms(fonts, face, core):
        score = fonts.score_layout(face, form, bw, bh, 0.6, 1.65, dst_w, dst_h, level, level_norm, fixed5=0, sigma=1.2)
        if score is None:
            continue
        best = max(best or 0, score)
    return best


def fit_line(fonts, face, text, guide, box, target, slope=0.0, scale=2, rounds=2, span=None, others=(), spellings=None):
    """Fit a full line, then return the parameters of its words.

    others are further places where the line may begin and end. spellings are the ways to write the
    text in this font, if not the usual ones.
    """
    x0, top, x1, base = box
    spans = [(x0, x1)]
    if span:
        l, r = span
        spans += [s for s in ((l, x1), (x0, r), (l, r)) if max(abs(s[0] - x0), abs(s[1] - x1)) > 3]
    spans += others
    def place(form):
        """The best rough position of one spelling on the measured box."""
        best = None
        line = Word(fonts, face, form)
        mixed = text.upper() != text
        cap = _cap_height(fonts, face) if "E" in fonts.chars[face] and not mixed else -line.top
        # The measured box spans letters only, not marks at either end. A tall
        # parenthesis, ! or ? may or may not have been counted, so compare both.
        for extra in ("", "()!?") if set(form) & set("()!?") else ("",):
            letters = [i for i, c in enumerate(form) if c.isalnum() or c in extra]
            if not letters:
                continue
            f, a, _ = line.parts[letters[0]]
            g, b, _ = line.parts[letters[-1]]
            left, width = a + PAD, b + g.shape[1] - PAD - (a + PAD)
            if cap <= 0 or width <= 0:
                continue
            # Ascenders, descenders and parentheses can mislead the height, and
            # a first or last letter fused with art the width.
            for l, r in spans:
                sx = (r - l) / width
                for factor in (1.0, 0.89, 0.79, 0.7) if mixed else (1.0,):
                    sy = factor * (base - top) / cap
                    if not 0.62 < sx / sy < 1.6:
                        continue
                    start = (l - sx * left, base - slope * (r - l) / 2, sx, sy, 0.0, 0.0, slope)
                    cover = line.draw(start, target.shape)
                    # Prefer the measured box unless another is clearly better.
                    score = agreement(cover, target, 1.3) - 0.02 * ((factor != 1) + ((l, r) != (x0, x1)))
                    if best is None or score > best[0]:
                        best = score, line, start
        return best

    tried = [p for form in spellings or forms(fonts, face, text) if (p := place(form))]
    best = max(tried, key=lambda p: p[0], default=None)
    if best and scale > 1 and text.upper() == text:
        # Comics faces draw two shapes of some letters, and a line may mix
        # them. A wrong shape shifts everything after it, so choose first.
        if "'" in best[1].text and "’" in fonts.chars[face]:
            other = place(best[1].marked.replace("'", "’"))
            # At this size both fit. The slanted mark is the usual one in print.
            if other and other[0] > best[0] - 0.01:
                best = other
        for ch in dict.fromkeys(c for c in best[1].text if c.isalpha() and second_capitals(fonts, face)):
            swap = ch.swapcase()
            if swap not in fonts.chars[face] or ch in "Ii" and not plain_i(fonts, face):
                continue
            a, b = (len(fonts.glyph(face, c)[0]) for c in (ch, swap))
            if not 0.82 < a / max(1, b) < 1.22:
                continue
            if swap == "I" and INNER_I.search(best[1].text.replace(ch, swap)):
                continue
            other = place(best[1].marked.replace(ch, swap))
            if other and other[0] > best[0] + 0.004:
                best = other
    if best is None:
        return
    score, line, start = best
    room = np.array([4.0, 3.0, 0.1 * start[2], 0.14 * start[3], 0.2, 0.5, 0.04, 0.7])
    p = refine(line, target, start, 1.1, room, scale, rounds)
    if p is None:
        return
    return agreement(line.draw(p[:7], target.shape), target, p[7]), line, p


def fit_words(line, p, target, slack=1.0, elastic=False):
    """Release each word from the line, then each letter from its word."""
    result = []
    fonts, face = line.fonts, line.face
    height = p[3] * _cap_height(fonts, face) if "E" in fonts.chars[face] else 20
    pos = 0
    drift = 0.0
    for token, marked in zip(line.text.split(" "), line.marked.split(" ")):
        word = Word(fonts, face, marked)
        run = p[2] * fonts.getlength(face, line.text[:pos])
        x, y = p[0] + run, p[1] + p[6] * run
        pos += len(token) + 1
        room = np.array(
            [0.28 * height, 0.08 * height, 0.06 * p[2], 0.05 * p[3], 0.05, 0.2, 0.025, 0.3]
        )
        q = refine(word, target, (x, y, *p[2:7]), p[7], room * slack)
        if q is None:
            return
        first = agreement(word.draw(q[:7], target.shape), target, q[7])
        if first < 0.93:
            # Over a long line small errors add up. Three pixels off, a stem already
            # locks onto its neighbour and stays there. Start a little to both sides.
            steps = list(np.array([-0.24, -0.12, 0.12, 0.24]) * height)
            if abs(drift) > 0.05 * height:
                # The letterer's word spacing differs. The words before tell by how much.
                steps += [drift, 1.5 * drift, drift - 0.2 * height, drift + 0.2 * height]
            for step in steps:
                other = refine(word, target, (x + step, y, *p[2:7]), p[7], room * slack)
                if other is None:
                    continue
                score = agreement(word.draw(other[:7], target.shape), target, other[7])
                if score > first + 0.02:
                    first, q = score, other
        if first > 0.85:
            drift = float(q[0] - x)
        if line.text.upper() != line.text and sum(c.isalpha() for c in token) >= 2:
            # A caption can set one name in italics. The line's slant is then a
            # compromise, so let the word try upright and slanted on its own.
            for skew in (0.0, 0.2):
                if abs(skew - q[4]) < 0.06:
                    continue
                start = (*q[:4], skew, *q[5:7])
                other = refine(word, target, start, q[7], room * slack)
                if other is None:
                    continue
                score = agreement(word.draw(other[:7], target.shape), target, other[7])
                if score > first + 0.006:
                    first, q = score, other
        word, q, shifts = fit_letters(word, q, target, height, elastic)
        cover = word.draw(q[:7], target.shape, shifts, scale=4)
        if result and ((cover > 0.5) & (result[-1][4] > 0.5)).sum() > 0.04 * (cover > 0.5).sum():
            # Two words can never share ink. One of them is in the wrong place.
            return
        result.append((word, q, shifts, agreement(cover, target, q[7]), cover))
    return result


def loosened(words, target):
    """Letters which touch in the font but not in print, moved apart by parts of a pixel.

    Yields wider and wider settings while the print still agrees with them.
    """
    shape = target.shape
    moves = [w[2].copy() for w in words]
    for _ in range(4):
        result, touched = [], False
        for (word, q, _, before, _), s in zip(words, moves):
            pieces = [word.draw(q[:7], shape, s, only=i) for i in range(len(word.parts))]
            for i, (a, b) in enumerate(zip(pieces, pieces[1:])):
                if (qa.grow(a > 0.4, 1) & (b > 0.4)).any():
                    s[i, 0] -= 0.2
                    s[i + 1, 0] += 0.2
                    touched = True
            cover = word.draw(q[:7], shape, s, scale=4)
            score = agreement(cover, target, q[7])
            if score < before - 0.012:
                return
            result.append((word, q, s.copy(), score, cover))
        if not touched:
            return
        yield result


def fit_letters(word, p, target, height, elastic=False):
    """Choose between letter forms and correct spacing by a fraction of a pixel.

    An approximate face also needs its own width for every letter.
    """
    shifts = np.zeros((len(word.parts), 4))
    shifts[:, 2:] = 1
    fonts, face = word.fonts, word.face

    wide = barred(word)
    if wide:
        plain, other = (agreement(w.draw(p[:7], target.shape), target, p[7]) for w in (word, wide))
        # The gap to the next letter may differ a little. Allow for it before judging.
        for step in np.arange(-3.0, 3.1, 1.0):
            s = shifts.copy()
            s[0, 0] = step
            other = max(other, agreement(wide.draw(p[:7], target.shape, s), target, p[7]))
        if other > plain + 0.008:
            word = wide
    pieces = [word.draw(p[:7], target.shape, only=i) for i in range(len(word.parts))]

    def score(w, s, i, rest):
        # Only the moving letter is redrawn, and only its surroundings compared.
        piece = w.draw(p[:7], target.shape, s, only=i)
        x, y, c, d = cv2.boundingRect((piece > 0.3).astype("uint8"))
        if not c:
            return -9.0, piece
        sl = np.s_[max(0, y - 7) : y + d + 7, max(0, x - 7) : x + c + 7]
        near = cv2.dilate(piece[sl], np.ones((5, 5), "uint8")) > 0.3
        cover = np.maximum(rest[sl], piece[sl])
        delta = blurred(cover, p[7])[near] - target[sl][near]
        return -float(np.square(delta).sum()), piece

    if (run := word.text.find("...")) >= 0:
        place_ellipsis(word, p, target, shifts, pieces, run, height)
    elif (end := re.search(r"(?<=\w)[.,](?=[\"”’']?$)", word.text)):  # Also NAUGHT." with its quote
        place_period(word, p, target, shifts, pieces, end.start(), height)
    for i, ch in enumerate(word.text):
        if ch in "'’" and 0 < i < len(word.text) - 1:
            place_apostrophe(word, p, target, shifts, pieces, i, height)

    reach = max(1.2, 0.11 * height)
    steps = (1.0, 0.5, 1.0, 0.5, 0.25, 0.25) if elastic else (1.0, 0.5, 0.25)
    for step in steps:
        for i, ch in enumerate(word.text):
            if ch == "." and "..." in word.text:
                continue
            limit = reach * (2 if ch in ".,'’\"“”:;!?-" else 1)
            others = [q for j, q in enumerate(pieces) if j != i]
            rest = np.max(others, axis=0) if others else np.zeros_like(target)
            value, piece = score(word, shifts, i, rest)
            options = [(value, word, shifts, piece)]
            moves = [(-step, 0, 0, 0), (step, 0, 0, 0), (0, -step, 0, 0), (0, step, 0, 0)]
            if elastic:
                moves += [(0, 0, -0.08 * step, 0), (0, 0, 0.08 * step, 0)]
                if ch in "()":
                    # Faces disagree most about how tall a parenthesis is.
                    moves += [(0, 0, 0, -0.08 * step), (0, 0, 0, 0.08 * step)]
            for move in moves:
                s = shifts.copy()
                s[i] += move
                if not 0.7 <= s[i, 2:].min() <= s[i, 2:].max() <= 1.3:
                    continue
                if abs(s[i, 0]) > limit or abs(s[i, 1]) > 0.6 * limit:
                    continue
                value, piece = score(word, s, i, rest)
                options.append((value - 0.01, word, s, piece))
            swap = ch.swapcase()
            if (step == 1.0 and swap != ch and not (i == 0 and wide is word) and swap in fonts.chars[face]
                    and (word.text.upper() != word.text or second_capitals(fonts, face))):
                a, b = fonts.glyph(face, ch)[0], fonts.glyph(face, swap)[0]
                # Only a second capital form, never a true lowercase letter.
                if (
                    plain_i(fonts, face) and not (
                        swap == "I" and INNER_I.search(word.text[:i] + swap + word.text[i + 1 :]))
                    if ch in "Ii"
                    else 0.82 < len(a) / max(1, len(b)) < 1.22
                ):
                    other = revised(word, word.text[:i] + swap + word.text[i + 1 :])
                    value, piece = score(other, shifts, i, rest)
                    options.append((value - 0.04 * abs(value), other, shifts, piece))
            _, word, shifts, pieces[i] = max(options, key=lambda o: o[0])
    for i, ch in enumerate(word.text):
        # Dots of an ellipsis are never commas, and must keep their spacing.
        if ch in ".," and "." not in (word.text[i - 1 : i], word.text[i + 1 : i + 2]):
            word, shifts = settle_point(word, p, target, shifts, i, pieces, height)
    return word, p, shifts


def place_ellipsis(word, p, target, shifts, pieces, run, height):
    """Move three dots as one unit. Alone, two of them can share one printed dot."""
    dots = range(run, run + 3)
    others = [q for j, q in enumerate(pieces) if j not in dots]
    rest = np.max(others, axis=0) if others else np.zeros_like(target)
    base = np.max([pieces[i] for i in dots], axis=0) > 0.3
    ys, xs = np.nonzero(base)
    if not len(ys):
        return
    m = max(4, round(0.45 * height))
    sl = np.s_[max(0, ys.min() - m) : ys.max() + m, max(0, xs.min() - m) : xs.max() + m]
    clear = cv2.dilate(rest[sl], np.ones((3, 3), "uint8")) < 0.1
    at = np.array([p[2] * word.parts[i][1] + shifts[i, 0] for i in dots])
    gap = 0.5 * (at[2] - at[0])
    if np.ptp(np.diff(at)) > 0.2 * max(1.0, np.diff(at).max()):
        # A font can pull the first dot below a Y. In print all three stand at the same distance.
        gap = float(np.diff(at).max())
    uneven = at[1] + gap * np.arange(-1, 2) - at

    def error(move):
        dx, dy, stretch = move
        s = shifts.copy()
        for k, i in enumerate(dots):
            s[i, 0] += dx + uneven[k] + (k - 1) * (stretch - 1) * gap
            s[i, 1] += dy
        drawn = [word.draw(p[:7], target.shape, s, only=i) for i in dots]
        cover = np.maximum(rest, np.max(drawn, axis=0))
        return float(np.square(blurred(cover, p[7])[sl] - target[sl])[clear].sum()), s, drawn

    reach = 0.4 * height
    trials = [(dx, 0.0, k) for dx in np.arange(-reach, reach + 0.1, 1.0) for k in (0.85, 1.0, 1.15, 1.3)]
    best = min(trials, key=lambda t: error(t)[0])
    for step in (0.5, 0.25):
        best = min([best, *((best[0] + a * step, best[1] + b * step, best[2] + 0.1 * c * step)
                            for a, b, c in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))],
                   key=lambda t: error(t)[0])
    _, moved, drawn = error(best)
    shifts[:] = moved
    for i, q in zip(dots, drawn):
        pieces[i] = q


def place_period(word, p, target, shifts, pieces, i, height):
    """Letterers tuck a period or comma under T, P, Y or a slanted D. The font's spacing does not."""
    rest = np.max([q for j, q in enumerate(pieces) if j != i], axis=0)
    ys, xs = np.nonzero(pieces[i] > 0.3)
    if not len(ys):
        return
    reach = 0.5 * height
    m = max(4, round(reach) + 3)
    sl = np.s_[max(0, ys.min() - 4) : ys.max() + 5, max(0, xs.min() - m) : xs.max() + m]
    clear = cv2.dilate(rest[sl], np.ones((3, 3), "uint8")) < 0.1

    def error(dx):
        s = shifts.copy()
        s[i, 0] += dx
        piece = word.draw(p[:7], target.shape, s, only=i)
        cover = np.maximum(rest, piece)
        return float(np.square(blurred(cover, p[7])[sl] - target[sl])[clear].sum()), s, piece

    start = error(0.0)
    best = min((error(dx) for dx in np.arange(-reach, reach + 0.1, 1.0)), key=lambda t: t[0])
    # A clear printed dot must explain the move.
    if best[0] < 0.6 * start[0]:
        shifts[:], pieces[i] = best[1], best[2]


def place_apostrophe(word, p, target, shifts, pieces, i, height):
    """Letterers leave a wide gap at an apostrophe, further than a letter may move."""
    rest = np.max([q for j, q in enumerate(pieces) if j != i], axis=0)
    ys, xs = np.nonzero(pieces[i] > 0.3)
    if not len(ys):
        return
    reach, rise = 0.45 * height, 0.15 * height
    m, n = max(4, round(reach) + 3), max(4, round(rise) + 3)
    sl = np.s_[max(0, ys.min() - n) : ys.max() + n + 1, max(0, xs.min() - m) : xs.max() + m + 1]
    clear = cv2.dilate(rest[sl], np.ones((3, 3), "uint8")) < 0.1

    def error(move):
        s = shifts.copy()
        s[i, :2] += move
        piece = word.draw(p[:7], target.shape, s, only=i)
        cover = np.maximum(rest, piece)
        return float(np.square(blurred(cover, p[7])[sl] - target[sl])[clear].sum()), s, piece

    start = error((0, 0))[0]
    step = max(1.0, height / 30)
    best = min(((dx, dy) for dx in np.arange(-reach, reach + 0.1, step) for dy in np.arange(-rise, rise + 0.1, 2 * step)),
               key=lambda t: error(t)[0])
    for step in (step / 2, step / 4):
        best = min([best, *((best[0] + a * step, best[1] + b * step)
                            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 2), (0, -2)))], key=lambda t: error(t)[0])
    # A printed mark must explain the move.
    value, moved, piece = error(best)
    if value < 0.6 * start:
        shifts[:], pieces[i] = moved, piece


def settle_point(word, p, target, shifts, i, pieces, height):
    """OCR confuses periods and commas. Place both, then let the print decide."""
    others = [q for j, q in enumerate(pieces) if j != i]
    rest = np.max(others, axis=0) if others else np.zeros_like(target)
    ys, xs = np.nonzero(word.draw(p[:7], target.shape, shifts, only=i) > 0.3)
    if not len(ys):
        return word, shifts
    m = max(4, round(0.3 * height))
    sl = np.s_[max(0, ys.min() - m) : ys.max() + m, max(0, xs.min() - m) : xs.max() + m]
    # Judge only this mark's own surroundings, not the letters next to it.
    clear = cv2.dilate(rest[sl], np.ones((3, 3), "uint8")) < 0.1
    results = []
    for mark in ".,":
        if mark not in word.fonts.chars[word.face]:
            continue
        trial = revised(word, word.text[:i] + mark + word.text[i + 1 :])
        s = shifts.copy()
        s[i, 1:] = 0, 1, 1

        def error(s, trial=trial):
            cover = np.maximum(rest, trial.draw(p[:7], target.shape, s, only=i))
            return float(np.square(blurred(cover, p[7])[sl] - target[sl])[clear].sum())

        # Where this mark should sit, seen through the same window and blur.
        alone = blurred(trial.draw(p[:7], target.shape, s, only=i), p[7])[sl] * clear
        rows = np.arange(alone.shape[0])[:, None]
        level = float((alone * rows).sum() / max(1e-6, alone.sum()))
        best = error(s)
        for step in (1.0, 0.5, 0.5, 0.25):
            for move in ((-step, 0, 0, 0), (step, 0, 0, 0), (0, -step, 0, 0), (0, step, 0, 0)):
                while True:
                    moved = s.copy()
                    moved[i] += move
                    value = error(moved)
                    if value >= best or np.abs(moved[i, :2]).max() > 0.35 * height:
                        break
                    best, s = value, moved
        # Keep the transcript unless the other mark explains the ink clearly better.
        results.append((best * (0.85 if mark == word.text[i] else 1), trial, s, level))
    trial, s = min(results, key=lambda r: r[0])[1:3]
    if trial.text == word.text or len(results) < 2:
        return word, shifts
    # A comma hangs below the baseline. Shape alone is not enough in a blur.
    ink = np.where(clear, target[sl], 0)
    ink = np.where(ink > 0.35, ink, 0)
    if not ink.any():
        return word, shifts
    level = float((ink * np.arange(len(ink))[:, None]).sum() / ink.sum())
    nearest = min(results, key=lambda r: abs(r[3] - level))[1]
    return (trial, s) if nearest.text == trial.text else (word, shifts)


@lru_cache(maxsize=1)
def vocabulary():
    """ENABLE, a public-domain English word list."""
    path = Path(__file__).with_name("models") / "words.txt.gz"
    return frozenset(gzip.decompress(path.read_bytes()).decode().split()) | {"a", "i"}


def split_reading(text):
    """Correct words which OCR joined across a gap, sometimes with a stray stroke.

    Art showing between two keylines can read as i or l: "delays to" became
    "delaysito". Unknown names pass, because their pieces are not words either.
    """
    known = vocabulary()
    pairs = set("am an as at be by do go he if in is it me my no of on or so to up us we".split())
    verbs = set("saw had was can did let got see may say ran met won owe get ask put".split())
    small_words = {"in", "is", "of", "to", "on", "at", "as", "for", "not", "was", "with", "that", "such", "like", "have"}

    def fix(match):
        word = match[0]
        low = word.lower()
        if low not in known and low[-1:] == "a" and low[-2:-1] in "tijl" and low[:-2] in small_words:
            # IN A with a stroke of art between the words, read as INTA.
            return word[:-2] + " " + word[-1]
        if low not in known and low[:1] == "i" and low[1:] in verbs:
            return word[0] + " " + word[1:]
        if len(low) < 5 or low in known:
            return word
        cuts = []
        for i in range(1, len(low)):
            options = [(i, i)]
            if low[i] in "il" and i + 1 < len(low):
                options.append((i, i + 1))
            for end, start in options:
                a, b = low[:end], low[start:]
                small = min(len(a), len(b))
                if any(len(part) == 2 and part not in pairs for part in (a, b)):
                    continue  # Rare words such as KA would break up names.
                if a in known and b in known and (small >= 2 or a in "ai" and len(b) > 3):
                    # Longer halves are less likely to match by chance.
                    cuts.append((small, -(start - end), word[:end] + " " + word[start:]))
        return max(cuts)[2] if cuts else word

    return re.sub(r"(?<!['’])\b[A-Za-z]+\b(?!['’])", fix, text)


def readings_of(token):
    """What a line may say. Its printed spacing decides about a missing space.

    A reading with a stray stroke is never offered: typeset, it would be a typo.
    """
    if re.search(r"(?<!\.)\.\.(?!\.)", token):
        # Nobody prints two dots. The print decides between one and three.
        return [r for form in (".", "...") for r in readings_of(re.sub(r"(?<!\.)\.\.(?!\.)", form, token))]
    if re.match(r"1 ?(?!ST\b)[A-Z]{2}", token):
        # The edge of a balloon can read as a 1 before the word. No word begins with a digit.
        return readings_of(token[1:].lstrip())
    if re.match(r"\([^()]{4,}$", token) or re.search(r"^[^()]{4,}\)$", token):
        # A curve of the drawing can read as a bracket. Its partner may stand in another line.
        return [token, *(r for r in readings_of(token.strip("()")) if r != token)]
    fixed = token if token.endswith("-") else split_reading(token)
    letters = [sum(c.isalpha() for c in t) for t in (token, fixed)]
    if letters[0] != letters[1]:
        return [fixed]
    return [token] if fixed == token else [token, fixed]


def without_stroke(token):
    """The known words left when the first or last letter was a line of the drawing.

    MUST before hatching can read as MUSTA, DISASTERS behind a line as ADISASTERS. Only the
    print can tell, so these are just proposals.
    """
    known = vocabulary()
    if (marked := re.fullmatch(r"([A-Za-z]{5,})([.,!?]+)", token)):  # AFATHER... beside a drawn hand
        word, marks = marked.groups()
        return [word[1:] + marks] if word.lower() not in known and word[1:].lower() in known else []
    if not re.fullmatch(r"[A-Za-z]{4,}", token) or token.lower() in known:
        return []
    return [w for w in (token[:-1], token[1:]) if w.lower() in known]


def without_lone_stroke(reading, words):
    """Drop a single letter at the end of a line which the print does not bear out, or None.

    A panel border before DISASTERS reads as A. The word itself then fits almost perfectly,
    while the letter fits hardly at all.
    """
    tokens = reading.split()
    if len(tokens) != len(words) or len(tokens) < 2:
        return None
    for lone, rest in ((0, slice(1, None)), (-1, slice(None, -1))):
        if (len(tokens[lone]) == 1 and tokens[lone].isalpha() and words[lone][3] < 0.8
                and min(w[3] for w in words[rest]) >= 0.97
                and all(t.strip(".,!?-").lower() in vocabulary() for t in tokens[rest])):
            return " ".join(tokens[rest]), words[rest]
    return None


def garbled(text):
    """Capitals ending in lowercase, such as ITcos for IT..., are a misreading."""
    return bool(re.search(r"[A-Z]{2,}[a-z]+", text))


def joined_fragments(lines):
    """Whole captions from overlapping OCR tiles, each of which cut the line off."""
    result = list(lines)
    for a in lines:
        for b in lines:
            (x, y, u, v), (c, d, e, f) = a[1], b[1]
            if not (x < c and u < e and c < u and abs(y - d) < 0.4 * a[3] and 0.7 < a[3] / b[3] < 1.4):
                continue
            left, right = clean_text(a[0]), clean_text(b[0])
            # The second read starts inside a word and repeats the end of the first.
            sizes = [n for n in range(8, min(len(left), len(right)) + 1) if left.endswith(right[:n])]
            if not sizes and " " in right:
                # The cut word itself is often misread, STARTED as TARTED with another first letter.
                right = right[right.index(" ") :]
                sizes = [n for n in range(12, min(len(left), len(right)) + 1) if left.endswith(right[:n])]
            if not sizes or len(right) == max(sizes):
                continue
            box = (min(x, c), min(y, d), max(u, e), max(v, f))
            pa, pb = np.asarray(a[2], float) + (x, y), np.asarray(b[2], float) + (c, d)
            top = lambda p, side: p[np.argsort(p[:, 0])][side]
            ends = [top(pa, slice(None, 2)), top(pb, slice(2, None))]
            q = [e[np.argsort(e[:, 1])] for e in ends]
            poly = np.array([q[0][0], q[1][0], q[1][1], q[0][1]]) - box[:2]
            result.append((left + right[max(sizes):], box, poly.astype("int32"), a[3]))
    return result


def remainders(lines, done):
    """The lines, with only the unset words of a rejected line whose others were read and set alone.

    Half a line in sharp type beside a soft half stands out more than a soft line.
    """
    printed = {(r["text"], *r["box"]) for r in done}
    whole = [l for l in lines if (l[0], *l[1]) in printed]
    result = []
    for text, (x, y, u, v), poly, h in lines:
        words = clean_text(text).split()
        q = np.asarray(poly) + (x, y)
        result.append((text, (x, y, u, v), poly, h))
        if len(words) < 2 or (text, x, y, u, v) in printed or not horizontal(poly):
            continue
        for part, (a, b, c, d), other, k in whole:
            some = clean_text(part).split()
            p = np.asarray(other) + (a, b)
            if (not 0 < len(some) < len(words) or not 0.75 < h / k < 1.33
                    or abs(q[:, 1].mean() - p[:, 1].mean()) > 0.3 * h
                    or p[:, 0].min() < q[:, 0].min() - 0.5 * h or p[:, 0].max() > q[:, 0].max() + 0.5 * h):
                continue
            if words[: len(some)] == some:
                rest, start, stop = words[len(some) :], p[:, 0].max() + 0.1 * h, q[:, 0].max()
            elif words[-len(some) :] == some:
                rest, start, stop = words[: -len(some)], q[:, 0].min(), p[:, 0].min() - 0.1 * h
            else:
                continue
            if stop - start < 0.5 * h:
                continue
            m = round(0.4 * h)
            top, low = int(q[:, 1].min()), int(q[:, 1].max())
            box = (max(0, int(start) - (m if start == q[:, 0].min() else 0)), y,
                   int(stop) + (m if stop == q[:, 0].max() else 0), v)
            left, right = int(start) - box[0], int(stop) - box[0]
            corners = np.array([[left, low - y], [left, top - y], [right, top - y], [right, low - y]])
            result[-1] = " ".join(rest), box, corners.astype("int32"), h
            break
    return result


def quoted(group):
    """Add the opening mark OCR missed when the block visibly ends a quotation."""
    texts = [r for row in group for r in row["readings"]]
    if not any(t.rstrip().endswith('"') and t.count('"') == 1 for t in texts):
        return
    first = min(group, key=lambda row: row["ink"][1])
    if any(t.startswith('"') for t in first["readings"]):
        return
    plain = [t for t in first["readings"] if t.isalpha()]
    first["readings"] = ['"' + t for t in sorted(plain, key=len)[:2]] + first["readings"]


def across_columns(line, lines):
    """Whether OCR read two neighbouring columns as one line, and also each by itself."""
    text, (x, _, u, _), _, h = line
    words = clean_text(text).split()
    if len(words) < 2:
        return False
    parts = [l for l in lines if l is not line and x - 0.5 * h <= l[1][0] and l[1][2] <= u + 0.5 * h
             and abs(l[1][1] + l[1][3] - line[1][1] - line[1][3]) < h]
    for a in parts:
        first = clean_text(a[0]).split()
        if not first or words[: len(first)] != first:
            continue
        for b in parts:
            # No word space is wider than a line is high. The crops are padded, the lines are not.
            if words[len(first) :] == clean_text(b[0]).split() and (
                    b[1][0] + np.asarray(b[2])[:, 0].min() - a[1][0] - np.asarray(a[2])[:, 0].max() > h):
                return True
    return False


def blocks(lines, taken):
    """Collect unfitted OCR lines, merge duplicate readings, and group neighbours."""
    unique = []
    lines = joined_fragments(lines)
    # A longer reading only overrules a shorter one if it is made of words. Strokes
    # of art beside a word can read as further letters, DO as ADOL.
    sound = [l for l in lines if not (
        l[0].isalpha() and len(l[0]) < 12 and l[0].lower() not in vocabulary()
        and any(o[0].lower() in vocabulary() and o[0].lower() in l[0].lower() and len(o[0]) >= 2
                and abs(o[1][1] - l[1][1]) < l[3] and l[1][0] <= o[1][0] and o[1][2] <= l[1][2]
                for o in lines if o is not l))]
    sound = [l for l in sound if not across_columns(l, sound)]
    lines = [l for l in sound if not partial_word(l[0], l[1], sound)]
    for text, box, poly, h in sorted(
        lines, key=lambda l: (garbled(l[0]), -len(clean_text(l[0])), -len(l[0].split()))
    ):
        token = clean_text(text)
        options = readings_of(token)
        token = options[0]
        if (
            not FIT_TEXT.fullmatch(token)
            or sum(c.isalpha() for c in token) < 2
            or not 9 <= h <= 88
            or not horizontal(poly)
        ):
            continue
        if re.match(r'"\.\.', token) and '"' not in token[1:]:
            # The first dots of a line can read as a quotation mark as well.
            options = [*options, *(o[1:] for o in options if o.startswith('"'))]
        if re.match(r"\.\.(?!\.)", clean_text(text)):
            # OCR cut off the first dot. Widen the crop to see it.
            more = min(box[0], round(0.8 * h))
            box = (box[0] - more, *box[1:])
            poly = np.asarray(poly) + (more, 0)
            options = [o for o in options if o.startswith("...")] or options
        q = np.asarray(poly) + np.array(box[:2])
        x, y = q.min(0)
        u, v = q.max(0)
        same = [
            r
            for r in unique
            if min(u, r["ink"][2]) - max(x, r["ink"][0]) > 0.6 * (u - x)
            and min(v, r["ink"][3]) - max(y, r["ink"][1]) > 0.55 * (v - y)
        ]
        if same and garbled(text):
            continue
        if same:
            same[0]["polys"].append(poly)
            for option in options:
                if option not in same[0]["readings"]:
                    same[0]["readings"].append(option)
            continue
        unique.append(
            dict(text=text, box=box, poly=poly, h=h, ink=(x, y, u, v), readings=options, polys=[poly])
        )
    groups = []
    for row in sorted(unique, key=lambda r: r["ink"][1]):
        x, y, u, v = row["ink"]
        home = None
        for g in groups:
            for other in g:
                a, b, c, d = other["ink"]
                # A caption line without tall letters measures low and begins further down.
                low = row["readings"][0] == row["readings"][0].lower()
                reach = max(row["h"], other["h"]) if low else row["h"]
                if (
                    min(u, c) - max(x, a) > 0.25 * min(u - x, c - a)
                    and -0.75 * row["h"] < y - d < 0.8 * reach
                    and 0.62 < row["h"] / other["h"] < 1.6
                ):
                    home = g
        if home is None:
            groups.append([row])
        else:
            home.append(row)
    for g in groups:
        quoted(g)
    return [g for g in groups if any(not taken(r) for r in g)]


def poly_slope(poly):
    """Baseline direction of the OCR polygon, whichever corner it starts at."""
    q = np.asarray(poly, "f")
    q = q[np.argsort(q[:, 1])]
    low = q[2:][np.argsort(q[2:, 0])]
    high = q[:2][np.argsort(q[:2, 0])]
    slopes = [(e[1, 1] - e[0, 1]) / max(1.0, e[1, 0] - e[0, 0]) for e in (low, high)]
    return float(np.clip(np.mean(slopes), -0.2, 0.2))


def poly_span(poly):
    """Where OCR saw the line begin and end."""
    x = np.asarray(poly)[:, 0]
    return float(x.min()), float(x.max())


def as_drawn(score, p):
    """Prefer the style which fits without making its strokes thicker or thinner.

    A thinned bold can match the print of a regular weight almost perfectly, and so
    can a tilted roman that of an italic.
    """
    return score - 0.03 * abs(float(p[5])) - 0.04 * abs(float(p[4]))


_PREPARED_CACHE = OrderedDict()


def _prepare_group(group, ref):
    key = (id(ref), ref.shape, tuple((r["box"], r["readings"][0], r["h"], len(r["polys"])) for r in group))
    hit = _PREPARED_CACHE.get(key)
    if hit is not None and hit[0] is ref:
        _PREPARED_CACHE.move_to_end(key)
        return hit[1]
    prepared = []
    for row in group:
        x, y, u, v = row["box"]
        guide = ref[y:v, x:u]
        box = ink_box(guide, row["poly"], row["h"], row["readings"][0].upper() != row["readings"][0])
        if box is None or box[3] - box[1] < 7:
            continue
        slope = float(np.median([poly_slope(p) for p in row["polys"]]))
        prepared.append((row, guide, box, lettering_only(guide, row["poly"]), slope))
    _PREPARED_CACHE[key] = (ref, prepared)
    if len(_PREPARED_CACHE) > 8:
        _PREPARED_CACHE.popitem(last=False)
    return prepared


def rank(group, ref, faces, fine=True):
    """Give every line of a block one vote on the face, so a single word cannot choose."""
    prepared = _prepare_group(group, ref)
    letters = [sum(c.isalpha() for c in r["readings"][0]) for r, *_ in prepared]
    if sum(letters) < (6 if len(faces) > 4 else 3):
        return prepared, []

    levels = [_glance_level(box, target, slope) for _, _, box, target, slope in prepared]

    def total(call, pool, with_level=False):
        scored = []
        for fonts, face in pool:
            if with_level:
                values = [
                    glance(fonts, face, r["readings"][0], *rest, prepared_level=lv)
                    for (r, *rest), lv in zip(prepared, levels)
                ]
            else:
                values = [
                    call(fonts, face, r["readings"][0], *rest) for r, *rest in prepared
                ]
            found = [v is not None for v in values]
            if np.dot(letters, found) < 0.6 * sum(letters):
                # Wildly different widths, or missing glyphs, in most lines.
                continue
            # One unreadable line must not veto a balloon, but it counts against.
            values = [0.6 if v is None else v if np.isscalar(v) else as_drawn(v[0], v[2]) for v in values]
            scored.append((float(np.average(values, weights=letters)), fonts, face))
        return sorted(scored, key=lambda s: -s[0])

    short = total(glance, faces, with_level=True)[:9]
    coarse = total(lambda *a: fit_line(*a, scale=1, rounds=1), [s[1:] for s in short])
    if not fine:
        return prepared, coarse
    return prepared, total(fit_line, [s[1:] for s in coarse[:4]])


MARK_SIZES = {
    ".": (0.07, 0.36, 0.07, 0.36),
    ",": (0.07, 0.42, 0.12, 0.6),
    "'": (0.05, 0.4, 0.12, 0.55),
    "-": (0.18, 0.9, 0.05, 0.3),
}
MARK_SIZES["’"] = MARK_SIZES["'"]


def islands(guide, taken):
    """Small dark shapes which no fitted letter has claimed."""
    n, labels, stats, centers = cv2.connectedComponentsWithStats(
        (guide < 140).astype("uint8")
    )
    free = np.bincount(labels[~taken], minlength=n) >= 0.75 * stats[:, 4]
    keep = [k for k in range(1, n) if free[k] and stats[k, 4] >= 3]
    return labels, stats, centers, keep


def is_mark(ch, rect, cap):
    a, b, c, d = MARK_SIZES[ch]
    return a * cap <= rect[2] <= b * cap and c * cap <= rect[3] <= d * cap


def ellipsis(stats, centers, keep, x, baseline, slope, cap, right):
    """Three equal, evenly spaced dots on the baseline, straight after a word."""
    dots = [
        k
        for k in keep
        if is_mark(".", stats[k], cap)
        and x - 0.05 * cap < centers[k][0] < x + 1.9 * cap
        and abs(centers[k][1] - baseline - slope * (centers[k][0] - x) + 0.09 * cap)
        < 0.17 * cap
    ]
    dots.sort(key=lambda k: centers[k][0])
    found = []
    for i, a in enumerate(dots):
        for j in range(i + 1, len(dots)):
            for c in dots[j + 1 :]:
                b = dots[j]
                g1, g2 = centers[b][0] - centers[a][0], centers[c][0] - centers[b][0]
                if not 0.17 * cap < min(g1, g2) or max(g1, g2) > 1.3 * min(g1, g2):
                    continue
                if max(g1, g2) > 0.62 * cap or centers[a][0] - x > 0.75 * cap:
                    continue
                size = [stats[k, 4] for k in (a, b, c)]
                line = centers[a][1] + centers[c][1] - 2 * centers[b][1]
                if max(size) <= 1.9 * min(size) and abs(line) < 0.12 * cap:
                    found.append((a, b, c))
    if len(found) != 1:
        return []
    # A row of halftone looks the same, but its dots continue at the same
    # spacing on most sides. A few specks of art nearby prove nothing.
    size = np.median([stats[k, 4] for k in found[0]])
    pitch = (centers[found[0][2]][0] - centers[found[0][0]][0]) / 2
    around = 0
    for k in keep:
        if k in found[0] or not 0.45 * size < stats[k, 4] < 2.2 * size:
            continue
        if max(stats[k, 2], stats[k, 3]) > 0.36 * cap:
            continue
        apart = min(np.hypot(*(centers[k] - centers[j])) for j in found[0])
        around += 0.6 * pitch < apart < 1.3 * pitch
    if around >= 4:
        return []
    return list(found[0])


def stamp_mark(fonts, face, ch, ids, labels, stats, guide, p):
    """Register a detached mark on its own printed shape."""
    x, y, w, h = map(int, stats[ids[0]][:4])
    word = Word(fonts, face, ch)
    own = np.isin(labels, ids)
    target = np.where(qa.grow(own, 2) & (own | (labels == 0)), 255 - guide.astype("f"), 0)
    target /= 255
    sx = float(np.clip(w / max(1, word.right - word.left), 0.7 * p[2], 1.4 * p[2]))
    sy = float(np.clip(h / max(1, word.bottom - word.top), 0.7 * p[3], 1.4 * p[3]))
    start = (
        x + w / 2 - sx * (word.left + word.right) / 2,
        y + h / 2 - sy * (word.top + word.bottom) / 2,
        sx, sy, p[4], 0.0, 0.0,
    )
    room = np.array([1.5, 1.5, 0.3 * sx, 0.3 * sy, 0.08, 0.5, 1e-3, 0.5])
    q = refine(word, target, start, p[7], room, scale=3)
    if q is None:
        return
    cover = word.draw(q[:7], guide.shape, scale=6)
    score = agreement(cover, target, q[7])
    return (score, cover) if score >= 0.95 else None


def paint(out, guide, cover, allowed, owned):
    """Print coverage on its white keyline. Return the changed area or None."""
    core = cover > 0.02
    zone = qa.grow(cover > 0.3, 2) | core
    # Another line's blank padding may be shared, its ink may not.
    # At a grazing contact the ink which is already there stays.
    touch = owned & core & (out < 230)
    if not allowed[zone].all() or touch.sum() > 0.015 * core.sum():
        return
    rim = zone & ~qa.grow(cover > 0.3, 1)
    if rim.sum() and (guide[rim] > 150).mean() < 0.62:
        return
    zone = ((zone & ~owned) | core) & ~touch
    out[zone] = np.rint(255 * (1 - cover[zone])).astype("uint8")
    # The rest of the keyline is paper, except where art really crosses it.
    edge = qa.grow(zone, 1) & ~zone & allowed & ~owned & (guide > 185)
    out[edge] = np.maximum(out[edge], guide[edge])
    return zone


def unprinted(words, guide):
    """A letter set where the print has no ink for a good part of it, as a list of (letter, word).

    OCR can read lines of the drawing as a letter: two strokes before USING make FUSING.
    The other letters then still score well enough to carry the word.
    """
    dark = cv2.erode(guide, np.ones((3, 3), "uint8")) < 190
    missing = []
    for word, q, shifts, *_ in words:
        for i, ch in enumerate(word.text):
            # A stroke of the drawing also reads as a bracket, and an apostrophe can land beside its place.
            if ch.isalnum() or ch in "()'’\"“”!?":
                ink = word.draw(q[:7], guide.shape, shifts, only=i) > 0.5
                if ink.any() and dark[ink].mean() < (0.75 if ch.isalnum() else 0.85 if ch in "()" else 0.6 if ch in "!?" else 0.5):
                    missing.append((ch, word.text))
        if len(word.text) > 1 and word.text.isalpha():
            # Black art before a word is dark under any letter. Only a real one has paper round it.
            pieces = [word.draw(q[:7], guide.shape, shifts, only=i) for i in range(len(word.text))]
            whole = qa.grow(np.max(pieces, axis=0) > 0.3, 1)
            rims = [guide[band] > 128 if (band := qa.grow(piece > 0.3, 3) & ~whole).any() else np.ones(1)
                    for piece in pieces]
            light = [float(rim.mean()) for rim in rims]
            for i in (0, len(light) - 1):
                if light[i] < 0.45 and min(light[:i] + light[i + 1 :]) > 0.8:
                    missing.append((word.text[i], word.text))
    return missing


def raise_dot(own, guide, out, x, y, w, h):
    """Move the upper dot just drawn to the height at which English prints it."""
    n, labels, stats, centers = cv2.connectedComponentsWithStats((own > 0.3).astype("uint8"))
    if n != 3:
        return
    upper = 1 + int(np.argmin(centers[1:, 1]))
    height = centers[upper][1]
    # The printed dot, looked for above the middle between both dots.
    low = int((centers[1][1] + centers[2][1]) / 2)
    top, left = max(0, y - round(0.6 * h)), max(0, x - 2)
    ink = np.maximum(0, 200.0 - guide[top:low, left : x + w + 2])
    if ink.sum() < 100:
        return
    move = float((ink.sum(1) * np.arange(top, low)).sum() / ink.sum()) - height
    if not 1.0 < -move < 0.7 * h:
        return
    dot = np.where(qa.grow(labels == upper, 2) & (labels != 3 - upper), own, 0).astype("f")
    moved = cv2.warpAffine(dot, np.float32([[1, 0, 0], [0, 1, move]]), dot.shape[::-1])
    out[dot > 0.02] = 255
    np.minimum(out, np.rint(255 * (1 - moved)).astype("uint8"), out=out)


def clear_colons(words, guide, out, allowed, fixed):
    """The upper dot of a printed colon can stand higher than the one of the font. Set it there."""
    for word, q, shifts, *_ in words:
        for i, ch in enumerate(word.text):
            if ch not in ":;":
                continue
            own = word.draw(q[:7], guide.shape, shifts, only=i)
            x, y, w, h = cv2.boundingRect((own > 0.1).astype("uint8"))
            if not w:
                continue
            rest = [word.draw(q[:7], guide.shape, shifts, only=j) for j in (i - 1, i + 1) if 0 <= j < len(word.text)]
            near = qa.grow(np.max([own, *rest], axis=0) > 0.02, 1)
            spot = np.zeros(guide.shape, bool)
            spot[max(0, y - round(0.6 * h)) : y + h, max(0, x - 2) : x + w + 2] = True
            spot &= ~near & allowed & ~fixed
            # Only on paper. Art may pass behind a colon elsewhere.
            ring = qa.grow(spot, 3) & ~qa.grow(spot, 1) & ~near
            if ring.any() and (guide[ring] > 200).mean() > 0.6:
                out[spot] = 255
                raise_dot(own, guide, out, x, y, w, h)


def clear_apostrophes(words, guide, out, allowed, fixed):
    """A speck of art framed below an apostrophe reads as a second mark."""
    cleared = []
    for word, q, shifts, *_ in words:
        for i, ch in enumerate(word.text):
            if ch not in "'’":
                continue
            own = word.draw(q[:7], guide.shape, shifts, only=i) > 0.3
            if not own.any():
                continue
            x, y, w, h = cv2.boundingRect(own.astype("uint8"))
            base = int(q[1] + q[6] * (x - q[0]))
            cap = q[3] * -word.top
            labels, stats, centers, keep = islands(guide, own)
            for k in keep:
                size = max(stats[k, 2], stats[k, 3])
                if (abs(centers[k][0] - x - w / 2) < 0.3 * cap and size < 0.4 * cap
                        and y + h - 1 <= centers[k][1] < base):
                    spot = qa.grow(labels == k, 2) & ~qa.grow(own, 1)
                    if allowed[spot].all() and not fixed[labels == k].any():
                        out[spot & ~fixed] = 255
                        cleared.append(tuple(map(int, stats[k, :4])))
    return cleared


def clear_ghosts(guide, out, cover, poly, allowed, fixed):
    """Remove scan ink of this line which the new letters do not cover.

    Only on plain paper, and only islands inside the line itself.
    """
    line = np.zeros_like(guide)
    cv2.fillConvexPoly(line, np.asarray(poly, "int32"), 1)
    # The OCR box can cut off the tips of tall letters. Beyond it, only their
    # faint remains count. Darker marks may belong to another line.
    beyond = qa.grow(line > 0, 4) & (line == 0)
    near = qa.grow(cover > 0.3, 5) & ((line > 0) | beyond)
    clean = ~qa.grow(cover > 0.02, 1)
    paper = near & clean
    if paper.sum() < 40 or (guide[qa.grow(cover > 0.3, 7) & ~qa.grow(cover > 0.3, 3)] > 215).mean() < 0.85:
        return
    n, labels, stats, _ = cv2.connectedComponentsWithStats(((out < 250) & clean).astype("uint8"))
    height = np.ptp(np.asarray(poly)[:, 1])
    inside = np.bincount(labels[paper], minlength=n)
    for k in range(1, n):
        # A stroke of the drawing continues beyond the lettering.
        if inside[k] >= 0.9 * stats[k, 4] and max(stats[k, 2:4]) < 0.5 * height:
            if beyond[labels == k].any() and out[labels == k].min() < 150:
                continue
            spot = (labels == k) & allowed & ~fixed
            out[spot] = 255


def finish_line(fonts, face, words, p, guide, out, allowed, owned):
    """Add the dots after a line which OCR did not report."""
    cap = p[3] * _cap_height(fonts, face)
    cover = np.max([w[-1] for w in words], axis=0)
    text = words[-1][0].text
    if text[-1:] in ".!?-," or "." not in fonts.chars[face]:
        return cover, ""
    word, q = words[-1][:2]
    end = q[0] + q[2] * word.right
    labels, stats, centers, keep = islands(guide, qa.grow(cover > 0.3, 1) | owned)
    base = q[1] + q[6] * (end - q[0])
    ids = ellipsis(stats, centers, keep, end, base, q[6], cap, guide.shape[1])
    if not ids:
        return cover, ""
    parts = [stamp_mark(fonts, face, ".", [k], labels, stats, guide, q) for k in ids]
    if any(c is None for c in parts):
        return cover, ""
    return np.max([cover, *(c for _, c in parts)], axis=0), "..."


def quality(guide, out, cover, poly, height, before=None):
    """Use the page's independent lettering checks on the finished line.

    With the page as it was before, small marks of the drawing between the letters which
    it did not show either are left out. This line cannot have removed them.
    """
    sample = qa.glyphs(guide, poly, height)
    ink = cover > 0.5
    if sample is None:
        n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 128).astype("uint8"))
        hit = np.bincount(labels[ink], minlength=n) >= 0.6 * stats[:, 4]
        hit[0] = False
        if not hit.any():
            return ["no print"], {}, None
        sample = hit[labels], labels, np.flatnonzero(hit), stats[:, 4]
    if before is not None:
        mask, labels, ids, area = sample
        text = labels[qa.grow(cover > 0.1, 1)]
        gone = np.bincount(labels[(before > 180) & (guide < 128)], minlength=len(area))
        kept = [k for k in ids if gone[k] < 0.8 * (dark := int(((labels == k) & (guide < 128)).sum())) or not dark
                or (text == k).any() or np.ptp(np.nonzero(labels == k)[0]) + 1 >= 0.35 * height]
        if kept and len(kept) < len(ids):
            sample = mask & np.isin(labels, kept), labels, np.asarray(kept), area
    errors, metrics = qa.lettering(guide, out, sample, height)
    return errors, metrics, sample


def measured_dashes(text, line, p, guide):
    """OCR reports every dash as a hyphen. Its printed length tells which it is."""
    fonts, face = line.fonts, line.face
    kinds = [c for c in "-–—" if c in fonts.chars[face]]
    if len(kinds) < 2 or text.upper() == text or not (text[0] in "-–—" or text[-1] in "-–—"):
        return text
    n, _, stats, centers = cv2.connectedComponentsWithStats((guide < 128).astype("uint8"))
    cap = p[3] * _cap_height(fonts, face)
    result = list(text)
    letters = [i for i, c in enumerate(line.text) if c.isalnum()]
    for edge, i, side in ((0, letters[0], -1), (-1, letters[-1], 1)):
        if text[edge] not in "-–—":
            continue
        field, left, _ = line.parts[i]
        x = p[0] + p[2] * (left + (PAD if side < 0 else field.shape[1] - PAD))
        mark, _, top, _ = fonts.glyph(face, "–" if "–" in kinds else kinds[0])
        _, row, _, tall = cv2.boundingRect(mark)
        y = p[1] + p[6] * (x - p[0]) + p[3] * (top + row + tall / 2)
        found = [
            stats[k, 2] for k in range(1, n)
            if stats[k, 3] < 0.25 * cap and stats[k, 2] > 1.6 * stats[k, 3]
            and abs(centers[k][1] - y) < 0.2 * cap
            and -0.15 * cap < side * (centers[k][0] - x) < 1.6 * cap
        ]
        if len(found) == 1:
            width = found[0] / p[2]
            result[edge] = min(kinds, key=lambda c: abs(np.log(cv2.boundingRect(fonts.glyph(face, c)[0])[2] / width)))
    return "".join(result)


# Names and sounds which were read right fit better than this.
UNKNOWN_SCORE = 0.955


def unknown_word(text):
    """Whether a line has a word which only its reading vouches for."""
    known = vocabulary()
    for word in re.findall(r"[A-Za-z][A-Za-z']*", text):
        word = word.lower()
        stem = re.sub(r"'(s|ll|re|ve|d|m|t)$", "", word)
        if len(set(word)) > 2 and not {word, stem, word.replace("'", "")} & known:
            return True
    return False


def dialogue_pool(engine):
    """Every face of the families this series uses for dialogue."""
    names = getattr(engine.search, "dialogue", ())
    faces = [(engine.fonts, i) for i in range(len(engine.fonts.faces))]
    faces += [(e.fonts, 0) for e, _ in engine.search.faces]
    return {name: [f for f in faces if f[0].family == name] for name in names}


def choose_families(engine, ref, lines):
    """Decide the family of each balloon from rigid whole words.

    Similar comic faces look alike once every letter may bend. Whole words keep
    their real proportions, and the longest lines of a balloon vote together.
    """
    pool = {name: faces for name, faces in dialogue_pool(engine).items() if faces}
    if len(pool) < 2:
        return []
    decided = []
    for group in blocks(lines, lambda r: False):
        if any(c.islower() for r in group for c in r["readings"][0]):
            continue
        size = lambda r: sum(c.isalpha() for c in r["readings"][0])
        voters = sorted(group, key=size, reverse=True)[:3]
        scores, leaders = {}, {}
        trials = {name: rank(voters, ref, faces, fine=False) for name, faces in pool.items()}
        rough = {name: t[1][0][0] for name, t in trials.items() if t[1]}
        top = max(rough, key=rough.get, default=None)
        rest = max((v for name, v in rough.items() if name != top), default=0)
        if top and rough[top] >= 0.93 and rough[top] - rest >= 0.05:
            # Already decided by whole lines. No need for the slower comparison.
            decided.append((group, top, {k: round(v, 4) for k, v in rough.items()},
                            [(f, i) for _, f, i in trials[top][1][:3]]))
            continue
        for name, (prepared, ranked) in trials.items():
            if not ranked:
                continue
            best = 0
            # Wider word spacing misleads the ranking of a lone long line. Then every
            # style is judged by its words.
            loose = len(group) == 1 and group[0]["readings"][0].count(" ") >= 3
            by_words = []
            for _, fonts, face in [(0, *f) for f in pool[name]] if loose else ranked[:1]:
                values, weights = [], []
                for row, guide, box, target, slope in prepared:
                    fit = fit_line(fonts, face, row["readings"][0], guide, box, target, slope,
                                   span=poly_span(row["poly"]))
                    words = fit and fit_words(fit[1], fit[2], target)
                    for w in words or ():
                        if sum(c.isalpha() for c in w[0].text) >= 2:
                            values.append(w[3])
                            weights.append(len(w[0].text))
                if values:
                    mean = float(np.average(values, weights=weights))
                    by_words.append((mean, fonts, face))
                    best = max(best, mean)
            scores[name] = best
            leaders[name] = [(fonts, face) for _, fonts, face in ranked[:3]]
            if loose:
                leaders[name] = [f[1:] for f in sorted(by_words, key=lambda f: -f[0])[:3]]
        order = sorted(scores, key=scores.get, reverse=True)
        if len(order) < 2 or sum(map(size, voters)) < 4:
            continue
        lead = scores[order[0]] - scores[order[1]]
        if scores[order[0]] >= 0.95 and lead >= 0.012:
            decided.append((group, order[0], {k: round(v, 4) for k, v in scores.items()},
                            leaders[order[0]]))
    return decided


def set_dialogue(engine, ref, image, lines, records, allowed, owned):
    """Print balloons of a secondary dialogue family, and reserve them.

    Returns the lines left for the other passes, and rejected lines to report.
    The older passes only know the primary family and would bend it to fit.
    """
    decided = choose_families(engine, ref, lines)
    reserved = [d for d in decided if d[1] != engine.fonts.family]
    rejected = []
    for group, name, _, faces in reserved:
        recover(engine, ref, image, lines, records, allowed, owned, groups=[group],
                only=name, choices=faces)
        done = {(r["text"], *r["box"][:2]) for r in records if r.get("accepted")}
        for item in group:
            if (item["text"], *item["box"][:2]) not in done:
                rejected.append(dict(text=item["text"], box=list(item["box"]), accepted=False,
                                     reason="dialogue fit", dialogue=name))
    for r in records:
        for group, name, scores, _ in reserved:
            if any(r["text"] == i["text"] and list(r["box"][:2]) == list(i["box"][:2]) for i in group):
                r["dialogue_scores"] = scores
    held = [item["ink"] for group, *_ in reserved for item in group]

    def free(line):
        q = np.asarray(line[2]) + np.array(line[1][:2])
        x, y = q.min(0)
        u, v = q.max(0)
        return not any(
            min(u, c) - max(x, a) > 0.5 * min(u - x, c - a)
            and min(v, d) - max(y, b) > 0.5 * min(v - y, d - b) for a, b, c, d in held)

    return [line for line in lines if free(line)], rejected


def recover(engine, ref, image, lines, records, allowed, owned, *, groups=None, only=None,
            choices=None):
    """Fit complete blocks after the letter-by-letter passes have given up."""
    from type_clusters import caption_font

    rows = {}
    for r in records:
        rows.setdefault((r["text"], *r["box"]), r)
    done = [r for r in records if r.get("accepted")]
    if groups is None:
        lines = remainders(lines, done)

    def taken(item):
        x, y, u, v = item["ink"]
        area = owned[int(y) : int(v), int(x) : int(u)]
        return any(
            min(u, r["box"][2]) - max(x, r["box"][0]) > 0.75 * (u - x)
            and min(v, r["box"][3]) - max(y, r["box"][1]) > 0.75 * (v - y)
            for r in done
        ) and area.mean() > 0.12

    def siblings(group):
        """Faces of the lines in this block which are already printed."""
        found = []
        for item in group:
            x, y, u, v = item["ink"]
            for r in done:
                a, b, c, d = r["box"]
                if (r.get("score", 0) >= 0.97 and (r.get("family"), r.get("face")) in pool
                        and min(u, c) - max(x, a) > 0.75 * (u - x)
                        and min(v, d) - max(y, b) > 0.75 * (v - y)):
                    found.append((r["family"], r["face"]))
        return found

    caption = caption_font(engine)
    exact = caption is getattr(engine.search, "caption", None)
    faces = [(engine.fonts, i) for i in range(len(engine.fonts.faces))]
    faces += [(e.fonts, 0) for e, _ in engine.search.faces]
    pool = {}
    for f, i in faces:
        pool.setdefault((f.family, f.styles[i]), (f, i))
    for group in blocks(lines, taken) if groups is None else groups:
        mixed = [any(c.islower() for c in r["readings"][0]) for r in group]
        if any(mixed) and not all(mixed):
            continue
        # Mixed-case narration has a single condensed face.
        # One balloon is one family. Lines already set decide for the others,
        # and only the weight or slant is still open.
        known = siblings(group) if not mixed[0] else []
        family = only or (known[0][0] if known and len({f for f, _ in known}) == 1 else None)
        options = [(caption, 0)] if mixed[0] else faces
        if family:
            options = choices or [face for key, face in pool.items() if key[0] == family]
        prepared, ranked = rank(group, ref, options, fine=not only)
        if family and not only and (not ranked or ranked[0][0] < 0.93):
            # One misjudged neighbour must not lock out a clearly better face.
            free = rank(group, ref, faces)[1]
            if free and free[0][1].family != family and (
                    not ranked or free[0][0] > ranked[0][0] + 0.03):
                family, ranked = None, free
        # Given choices were already proven on whole words. Uneven word spacing
        # lowers the score of a long line without saying anything about the font.
        if not ranked or ranked[0][0] < (0.6 if choices else 0.8):
            continue
        # Sibling weights of one family may tie. A different family may not.
        best, fonts, face = ranked[0]
        around = siblings(group) if not mixed[0] else []
        proven = set()
        # Only an open contest, won clearly, counts as decisive evidence.
        decisive = not mixed[0] and not family and best - next(
            (s for s, f, _ in ranked if f.family != fonts.family), 0) >= 0.02
        if not mixed[0]:
            # Related comic faces tie on soft print. Faces already proven on
            # this page settle a near tie, but never overrule a clear winner.
            proven = {(r["family"], r["face"]) for r in done if r.get("score", 0) >= 0.975}
            if family:
                proven |= {key for key in pool if key[0] == family}
            known = [s for s in ranked if (s[1].family, s[1].styles[s[2]]) in proven]
            if known and best - known[0][0] < 0.015:
                best, fonts, face = known[0]
                ranked = [known[0]]
        rival = next((s for s, f, _ in ranked if f.family != fonts.family), 0)
        if best - rival < 0.008:
            continue
        decided = fonts, face  # The loops below use other fonts for one line each.
        for item, guide, box, target, slope in prepared:
            if taken(item):
                continue
            x, y, u, v = item["box"]
            sl = np.s_[y:v, x:u]
            # Neighbouring lines share this crop. Only look at the line's own ink.
            inner = np.zeros_like(guide)
            cv2.fillConvexPoly(inner, np.asarray(item["poly"], "int32"), 1)
            printed = (inner > 0) & (guide < 90)
            if not printed.any() or owned[sl][printed].mean() > 0.35:
                continue
            fits, rigid = [], {}
            # Emphasis changes per line. With the family known, each line may
            # still choose between its weights and slants.
            styles = [decided]
            if family:
                styles += [i for i in options if i != decided]
            offered = item["readings"][:3]
            for reading in offered + [shorter for r in offered[:1] for shorter in without_stroke(r)]:
                if reading not in offered and max((f[0] for f in fits), default=0) >= 0.96:
                    break  # The whole word fits, so it is a name or a sound.
                begin, end = poly_span(item["poly"])
                stray = (end - begin) / max(1, len(offered[0]))
                # Without the stray letter the word begins or ends that much earlier.
                others = [] if reading in offered else [
                    (begin + k * stray, end) if offered[0].endswith(reading) else (begin, end - k * stray)
                    for k in (0.6, 0.8, 1.0, 1.2, 1.4)]
                for fonts, style in styles:
                    fit = fit_line(fonts, style, reading, guide, box, target, slope,
                                   span=(begin, end), others=others)
                    if fit and mixed[0] and (exactly := measured_dashes(reading, fit[1], fit[2], guide)) != reading:
                        fit = fit_line(fonts, style, exactly, guide, box, target, slope,
                                       span=poly_span(item["poly"])) or fit
                    words = fit and fit_words(fit[1], fit[2], target, elastic=mixed[0] and not exact)
                    rigid[reading, fonts, style] = min((w[3] for w in words or ()), default=0)
                    if words and min(w[3] for w in words) < 0.93 and (
                            fonts.family, fonts.styles[style]) in proven:
                        # Soft print of a face known from this page may need small
                        # corrections of letter width, never another face.
                        words = fit_words(fit[1], fit[2], target, elastic=True) or words
                    if words:
                        fits.append((min(w[3] for w in words), reading, fit[2], words, (fonts, style)))
                    if words and (rest := without_lone_stroke(reading, words)):
                        fits.append((min(w[3] for w in rest[1]), rest[0], fit[2], rest[1], (fonts, style)))
            whole = max((f[0] for f in fits if f[1] in offered), default=0)
            if (sure := [f for f in fits if f[1] not in offered and f[0] >= max(0.96, whole + 0.03)]):
                fits = sure
            else:
                fits = [f for f in fits if f[1] in offered]
            if not fits:
                continue
            row = rows.get((item["text"], *item["box"]))
            if row is None:
                # Later passes know only the rejected lines they saw before, so
                # this one joins the records if it is actually printed.
                row = {"text": item["text"], "box": list(item["box"]), "accepted": False}
            # The most similar style can still fail the print checks. Try the next.
            for score, reading, p, words, (fonts, style) in sorted(
                    fits, key=lambda f: -as_drawn(f[0], f[2]) - 0.015 * (bool(only) and f[4] == ranked[0][1:]))[:3]:
                row["block_fit"] = dict(family=fonts.family, face=fonts.styles[style],
                                        score=round(score, 4), block=round(best, 4),
                                        margin=round(best - rival, 4))
                # Art between two keylines can lower one word's score. It may only
                # pass on the evidence of a decisive block and its other words.
                typical = float(np.mean([w[3] for w in words]))
                strong = decisive and best >= 0.9 and len(prepared) >= 3
                # A balloon whose font is already decided needs less from a line
                # with art running through its letters.
                floor = 0.87 if strong and typical > 0.9 else 0.895 if only else 0.93
                if item["h"] < 26 and sum(c.isalpha() for c in item["text"]) >= 12:
                    # Even the right font cannot score higher against tiny, soft print.
                    # Many letters together still prove the match.
                    floor = min(floor, 0.915)
                if (around.count((fonts.family, fonts.styles[style])) >= 3 and len(set(around)) == 1
                        and rigid.get((reading, fonts, style), 0) >= 0.91):
                    # Every other line of this block is this very face. A line of the drawing read
                    # as a letter, USING as FUSING, only comes this far by stretching.
                    floor = min(floor, 0.91)
                named = getattr(engine.search, "dialogue", ())  # The families known for this series.
                usual = {engine.fonts.family, *named}
                if named and not mixed[0] and fonts.family not in usual and (
                        fonts.family, fonts.styles[style]) not in proven:
                    from vector_type import FOREIGN_SCORE
                    floor = max(floor, FOREIGN_SCORE)
                if unknown_word(reading):
                    # No dictionary can tell PORORON from DORORON, so the print has to.
                    floor = max(floor, UNKNOWN_SCORE)
                if re.search(r"\w\.\.\.\w", reading):
                    # What follows the dots can be set in another style, UPON...OOK with a slanted OOK.
                    floor = max(floor, 0.96)
                if score < floor:
                    continue
                if missing := unprinted(words, guide):
                    row.setdefault("tried", []).append([fonts.styles[style], round(score, 3), "unprinted", missing])
                    row["reason"] = "block unprinted letter"
                    continue
                # Dots can lie beyond the OCR box. Widen the canvas to reach them.
                wide = np.s_[y:v, x : min(ref.shape[1], u + round(1.6 * item["h"]))]
                extra = ref[wide].shape[1] - guide.shape[1]
                grown = [(*w[:4], np.pad(w[4], ((0, 0), (0, extra)))) for w in words]
                cover, dots = finish_line(fonts, style, grown, p, ref[wide], None, None, owned[wide])
                trial = image[wide].copy()
                zone = paint(trial, ref[wide], cover, allowed[wide], owned[wide])
                if zone is None:
                    row.setdefault("tried", []).append([fonts.styles[style], round(score, 3), "keyline"])
                    row["reason"] = "keyline"
                    continue
                errors, metrics, sample = quality(ref[wide], trial, cover, item["poly"], item["h"],
                                                  image[wide] if score >= 0.97 else None)
                if errors == ["merged"]:
                    for other in loosened(words, target):
                        apart = [(*w[:4], np.pad(w[4], ((0, 0), (0, extra)))) for w in other]
                        wider, marks = finish_line(fonts, style, apart, p, ref[wide], None, None, owned[wide])
                        again = image[wide].copy()
                        area = paint(again, ref[wide], wider, allowed[wide], owned[wide])
                        if area is None:
                            break
                        checked = quality(ref[wide], again, wider, item["poly"], item["h"],
                                          image[wide] if score >= 0.97 else None)
                        if not checked[0]:
                            errors, metrics, sample = checked
                            words, grown, cover, dots, trial, zone = other, apart, wider, marks, again, area
                            break
                if errors:
                    row.setdefault("tried", []).append([fonts.styles[style], round(score, 3), errors, metrics])
                    row["reason"] = "block " + ", ".join(errors)
                    continue
                clear_ghosts(ref[wide], trial, cover, item["poly"], allowed[wide], owned[wide])
                specks = clear_apostrophes(grown, ref[wide], trial, allowed[wide], owned[wide] | zone)
                clear_colons(grown, ref[wide], trial, allowed[wide], owned[wide])
                image[wide] = trial
                owned[wide] |= zone
                row["box"] = [x, y, x + trial.shape[1], v] if dots else row["box"]
                row.pop("reason", None)
                row.update(
                    accepted=True, family=fonts.family, face=fonts.styles[style],
                    score=round(score, 5), metrics=metrics, reading=reading,
                    glyphs=" ".join(w[0].text for w in words) + dots,
                    fitted_text="".join(c for c in reading if c.isalpha()),
                    added_marks=dots,
                    unfitted_components=sum(
                        not owned[wide][sample[1] == k].any() for k in sample[2]),
                )
                row.setdefault("search", {})["decision"] = "block"
                if not any(row is r for r in records):
                    records.append(row)
                if mixed[0]:
                    row["caption_face"] = True
                    row["approximate_face"] = not exact
                if specks:
                    row["cleared"] = [(a + x, b + y, c, d) for a, b, c, d in specks]
                break


def ink_ratio(guide, cover):
    """How much ink the scan has where a line stands, compared with the line as drawn. cover runs from 0 to 1."""
    return float(((255 - guide.astype("f")) * qa.grow(cover > 0.3, 2)).sum() / max(1, (255 * cover).sum()))


def even_weight(engine, ref, image, lines, records, allowed, owned):
    """Set a line in the weight of the lines around it when the print agrees.

    Soft scans make a short bold line look regular, and one stretched letter can favour the
    wrong weight. Beside its neighbours that shows.
    """
    fonts = engine.fonts
    geometry = {(t, *box): (p, h) for t, box, p, h in lines}
    good = [r for r in records if r.get("accepted") and r.get("family") == fonts.family and r.get("face")]
    for row in good:
        face = row["face"]
        geo = geometry.get((row["text"], *row["box"]))
        if face not in fonts.styles or not geo or not horizontal(geo[0]):
            continue
        poly, height = geo
        x, y, u, v = row["box"]
        near = [r for r in good if r is not row
                and min(u, r["box"][2]) - max(x, r["box"][0]) > 0.4 * min(u - x, r["box"][2] - r["box"][0])
                and abs((r["box"][1] + r["box"][3]) - (y + v)) / 2 < 2.6 * height]
        around = {r["face"] for r in near}
        if len({r["text"] for r in near}) < 2 or len(around) != 1 or not around <= set(fonts.styles) - {face}:
            continue
        usual = around.pop()
        guide = ref[y:v, x:u]
        target = lettering_only(guide, poly)
        ink = ink_box(guide, poly, height)
        if ink is None:
            continue
        trials = []
        for style in (fonts.styles.index(face), fonts.styles.index(usual)):
            fit = fit_line(fonts, style, row.get("reading") or clean_text(row["text"]), guide, ink, target,
                           poly_slope(poly), span=poly_span(poly))
            words = fit and fit_words(fit[1], fit[2], target)
            if not words:
                break
            cover = np.max([w[4] for w in words], axis=0)
            trials.append((min(w[3] for w in words), ink_ratio(guide, cover), cover, words))
        if len(trials) < 2 or trials[1][0] < max(0.95, trials[0][0] - 0.002):
            continue
        # The scan darkens all lines of a balloon alike. The right weight is as dark as those around it.
        beside = []
        for r in near:
            a, b, c, d = r["box"]
            beside.append(ink_ratio(ref[b:d, a:c], (255 - image[b:d, a:c].astype("f")) / 255 * owned[b:d, a:c]))
        level = float(np.median(beside))
        if abs(trials[1][1] - level) > abs(trials[0][1] - level):
            continue
        if "Bold" in face and trials[1][0] < trials[0][0] + 0.01:
            continue  # A single bold line is emphasis, unless the print clearly says otherwise.
        score, _, cover, words = trials[1]
        set_again(row, usual, score, cover, words, ref, image, geo, allowed, owned)


def set_again(row, face, score, cover, words, ref, image, geo, allowed, owned, why="even weight"):
    """Set a line which stands already in another weight. Returns whether that came out well."""
    (poly, height), (x, y, u, v) = geo, row["box"]
    guide, trial = ref[y:v, x:u], image[y:v, x:u].copy()
    trial[qa.grow(trial < 200, 1) & qa.grow(cover > 0.3, 3) & owned[y:v, x:u]] = 255
    free = allowed[y:v, x:u] | owned[y:v, x:u]
    zone = paint(trial, guide, cover, free, np.zeros_like(free))
    if zone is None:
        return False
    errors, metrics = quality(guide, trial, cover, poly, height)[:2]
    if errors:
        return False
    image[y:v, x:u] = trial
    owned[y:v, x:u] |= zone
    row.update(face=face, score=round(score, 5), glyphs=" ".join(w[0].text for w in words), metrics=metrics)
    row.setdefault("search", {})["decision"] = why
    return True


def balloons(rows):
    """Lines which stand below each other, as lists."""
    rows, groups = sorted(rows, key=lambda r: r["box"][1]), []
    for row in rows:
        x, y, u, v = row["box"]
        for group in groups:
            a, b, c, d = group[-1]["box"]
            if (0.3 * (d - b) < y - b < 1.4 * (d - b)
                    and min(u, c) - max(x, a) > 0.4 * min(u - x, c - a)):
                group.append(row)
                break
        else:
            groups.append([row])
    return groups


def one_weight(engine, ref, image, lines, records, allowed, owned):
    """Set all lines of a balloon in one weight where the scan shows no difference between them.

    Some prints are heavier than the regular font and lighter than the bold one. Line by line the choice
    is a guess then, and it changes from one line to the next. Real emphasis is darker in the scan too.
    """
    fonts = engine.fonts
    geometry = {(t, *box): (p, h) for t, box, p, h in lines}
    pairs = {"Regular": "Bold", "Italic": "Bold Italic"}
    pairs = {a: b for a, b in pairs.items() if a in fonts.styles and b in fonts.styles}
    for light, heavy in pairs.items():
        rows = [r for r in records if r.get("accepted") and r.get("family") == fonts.family
                and r.get("face") in (light, heavy) and (r["text"], *r["box"]) in geometry
                and horizontal(geometry[(r["text"], *r["box"])][0])]
        for group in balloons(rows):
            if len({r["face"] for r in group}) < 2:
                continue
            seen = []
            for row in group:
                poly, height = geometry[(row["text"], *row["box"])]
                x, y, u, v = row["box"]
                guide = ref[y:v, x:u]
                target, ink, trials = lettering_only(guide, poly), ink_box(guide, poly, height), {}
                for face in (light, heavy) if ink is not None else ():
                    fit = fit_line(fonts, fonts.styles.index(face), row.get("reading") or clean_text(row["text"]), guide,
                                   ink, target, poly_slope(poly), span=poly_span(poly))
                    words = fit and fit_words(fit[1], fit[2], target)
                    if words:
                        cover = np.max([w[4] for w in words], axis=0)
                        trials[face] = min(w[3] for w in words), cover, words, float(np.median([w[1][5] for w in words]))
                if len(trials) == 2:
                    seen.append((row, trials))
            # How much the strokes of the regular font have to grow to be as wide as the printed ones.
            tones = {face: [t[light][3] for r, t in seen if r["face"] == face] for face in (light, heavy)}
            if not all(tones.values()):
                continue
            step = float(np.median([t[light][3] - t[heavy][3] for _, t in seen]))
            apart = float(np.median(tones[heavy]) - np.median(tones[light]))
            if step <= 0 or apart > 0.55 * step:
                continue
            usual = max((light, heavy), key=lambda face: np.mean([t[face][0] for _, t in seen]))
            # The width of one line alone is a guess as well. All of them together tell it.
            grown = float(np.median([t[usual][3] for _, t in seen]))
            for row, trials in seen:
                score, cover, words, own = trials[usual]
                if abs(own - grown) > 0.55 * step:
                    continue  # This one is printed darker or lighter than the rest.
                cover = np.max([w[0].draw((*w[1][:5], grown, w[1][6]), cover.shape, w[2]) for w in words], axis=0)
                if score > 0.93 and score > trials[light if usual == heavy else heavy][0] - 0.02:
                    set_again(row, usual, score, cover, words, ref, image, geometry[(row["text"], *row["box"])],
                              allowed, owned, "one weight")


def finish_marks(engine, ref, image, lines, records, allowed, owned):
    """Replace scanned punctuation left beside letters which were already retyped."""
    from type_clusters import caption_font

    pool = {(engine.fonts.family, s): (engine.fonts, i) for i, s in enumerate(engine.fonts.styles)}
    for e, _ in engine.search.faces:
        pool.setdefault((e.fonts.family, e.fonts.styles[0]), (e.fonts, 0))
    caption = caption_font(engine)
    pool[caption.family, caption.styles[0]] = caption, 0
    geometry = {(t, *box): (p, h) for t, box, p, h in lines}
    for row in records:
        if not row.get("accepted") or row.get("added_marks"):
            continue
        geo = geometry.get((row["text"], *row["box"]))
        key = row.get("family"), row.get("face")
        if not geo or key not in pool or not horizontal(geo[0]):
            continue
        poly, height = geo
        text = clean_text(row["text"])
        if not FIT_TEXT.fullmatch(text) or row.get("partial"):
            continue
        fonts, face = pool[key]
        x, y, u, v = row["box"]
        # Reach past both ends of the OCR box, where it may have cut off dots.
        shift = min(x, round(0.9 * height))
        x -= shift
        poly = np.asarray(poly) + (shift, 0)
        wide = np.s_[y:v, x : min(ref.shape[1], u + round(1.6 * height))]
        guide = ref[wide]
        labels, stats, centers, keep = islands(guide, owned[wide])
        if not keep:
            continue
        bare = guide[:, : u - x]
        box = ink_box(bare, poly, height, text.upper() != text)
        if box is None:
            continue
        slope = poly_slope(poly)
        target = lettering_only(bare, poly)
        fit = fit_line(fonts, face, text, bare, box, target, slope)
        if not fit or fit[0] < 0.75:
            continue
        _, line, p = fit
        cap = p[3] * _cap_height(fonts, face)
        found = []
        used = set()
        # The fitted line predicts where every mark must be.
        # A line set as a block already has the marks of its transcript.
        for i, ch in enumerate("" if row.get("reading") else line.text):
            if ch not in MARK_SIZES or ch not in fonts.chars[face]:
                continue
            f, left, top = line.parts[i]
            px = p[0] + p[2] * (left + f.shape[1] / 2)
            py = p[1] + p[3] * (top + len(f) / 2) + p[6] * (px - p[0])
            near = [
                k for k in keep
                if k not in used and is_mark(ch, stats[k], cap)
                and abs(centers[k][0] - px) < 0.4 * cap and abs(centers[k][1] - py) < 0.2 * cap
            ]
            if near:
                k = min(near, key=lambda k: abs(centers[k][0] - px))
                used.add(k)
                found.append((ch, k))
        dotted = []
        if text[-1:].isalpha():
            end = p[0] + p[2] * line.right
            for k in ellipsis(stats, centers, keep, end, p[1] + p[6] * (end - p[0]),
                              p[6], cap, guide.shape[1]):
                if k not in used:
                    dotted.append((".", k))
        if text[:1].isalpha() or re.match(r"\.\.[A-Za-z]", text):
            # OCR drops leading dots or reads only two of them.
            first = next(i for i, c in enumerate(line.text) if c.isalpha())
            start = p[0] + p[2] * (line.parts[first][1] + PAD)
            every = islands(guide, np.zeros_like(guide, bool))
            width = guide.shape[1]
            mirror = every[2].copy()
            mirror[:, 0] = width - 1 - mirror[:, 0]
            dots = ellipsis(every[1], mirror, every[3], width - 1 - start,
                            p[1] + p[6] * (start - p[0]), -p[6], cap, width)
            dotted += [(".", k) for k in dots if k in keep and k not in used]
        found += dotted
        added = ""
        before = image[wide].copy(), owned[wide].copy()
        expected = [k for _, k in dotted]
        printed = set()
        for ch, k in found:
            # OCR confuses a period with a comma. The printed shape decides.
            shapes = [c for c in (".," if ch in ".," else ch) if c in fonts.chars[face]]
            fits = [(c, stamp_mark(fonts, face, c, [k], labels, stats, guide, p)) for c in shapes]
            fits = [(*f, c) for c, f in fits if f]
            if not fits:
                continue
            _, cover, ch = max(fits, key=lambda f: f[0])
            trial = image[wide].copy()
            zone = paint(trial, guide, cover, allowed[wide], owned[wide])
            if zone is None:
                continue
            image[wide] = trial
            owned[wide] |= zone
            added += ch
            printed.add(k)
        if printed & set(expected) and not set(expected) <= printed:
            # Part of an ellipsis is a typo. Restore the scan.
            image[wide], owned[wide] = before
            added = ""
        if added:
            marks = row.setdefault("fitted_marks", {})
            marks["glyphs"] = marks.get("glyphs", "") + added
            if "unfitted_components" in row:
                row["unfitted_components"] = max(0, row["unfitted_components"] - len(added))
