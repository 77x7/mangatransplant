"""Fit an existing English line to supplied font outlines. Never infer new dialogue."""

import copy
from collections import OrderedDict
import functools
import hashlib
import json
import multiprocessing
import os
import pickle
import re
import zipfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFont, __version__ as PILLOW

import native

FACES = ("Roman", "Italic", "Bold Italic")
SIZE = 96
LINE_WORKERS = int(os.environ.get("MT_LINE_WORKERS", 1))  # For a page with very many lines.
LINE_MEMORY = 4.5  # GB which must be free for them.
FACTS = Path(os.environ.get("MT_FONT_FACTS", Path.home() / f".cache/mangatransplant/font-facts/1-{PILLOW}"))
_HASH_CACHE_PATH = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mangatransplant" / "font_hashes.json"
_HASH_CACHE = None
_fitted = None  # What fits_ahead() found for the page in work.


def _file_sha256(path, st=None):
    """Fast file sha256 cached by (mtime_ns, size), re-hashing whenever a file changes."""
    global _HASH_CACHE
    if _HASH_CACHE is None:
        try:
            _HASH_CACHE = json.loads(_HASH_CACHE_PATH.read_text()) if _HASH_CACHE_PATH.is_file() else {}
        except (OSError, ValueError):
            _HASH_CACHE = {}
    st = st or path.stat()
    key = str(path)
    entry = _HASH_CACHE.get(key)
    if entry and entry[0] == st.st_mtime_ns and entry[1] == st.st_size:
        return entry[2], None
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    _HASH_CACHE[key] = [st.st_mtime_ns, st.st_size, digest]
    return digest, data


def _free_memory():
    try:
        return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1e6
    except (OSError, TypeError):
        return 0


def normalize(text):
    """Wild Words has a crossbar I for the pronoun and a narrow i inside words."""
    s = text.translate(
        str.maketrans(
            {"’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "‑": "-", "‐": "-"}
        )
    )
    # Hand-lettered digits can be indistinguishable from O, B and S.
    if re.search("[a-z0-9]", s) or not re.fullmatch(r"[ -~]+", s):
        return ""
    return re.sub(r"(?<=[A-Z])I|I(?=[A-Z])", "i", s.strip())


def partial_word(text, box, lines):
    """A wider OCR observation can veto a fragment even if its own fit fails."""
    x, y, u, v = box
    token = text.strip().upper()
    for other, (a, b, c, d), _, _ in lines:
        if len(other) <= len(token) or c-a < u-x + 3:
            continue
        if min(c, u) - max(a, x) < .88 * (u-x):
            continue
        if min(v, d) - max(y, b) < .72 * (v-y):
            continue
        # Permit a complete word inside a phrase. Apostrophes are part
        # of a word, and a cut through a second word also vetoes a phrase.
        phrase = other.upper()
        if token in phrase and not re.search(
            r"(?<![A-Z0-9'’])" + re.escape(token) + r"(?![A-Z0-9'’])", phrase
        ):
            return True
    return False


def series_key(title):
    return re.sub("[^a-z0-9]", "", title.casefold())


def infer_series(path):
    # mloader prefixes some filenames with a zero-based page number.
    title = re.sub(r"^\d+\s*-\s*", "", Path(path).stem)
    return title.split(" - ")[0]


def form_text(text, alternate):
    # normalize() has already separated the stand-alone I from internal i.
    return "".join(ch.lower() if alternate and ch != "I" else ch for ch in text)


TYPED_LOOSELY = .985  # Below this similarity the other ways to type a line are tried.


def typed_forms(text):
    """The ways a line in capitals can be typed in a font with a second set of them in the small letters."""
    small = form_text(text, True)
    first = re.match(r"[^A-Za-z]*([a-hj-z])", small)  # A capital I would show its bars.
    ways = [text, small]
    if first:
        ways.append(small[: first.start(1)] + first[1].upper() + small[first.end():])
    ways.append(re.sub(r"(^|(?<=[\s.-]))([a-hj-z])", lambda m: m[2].upper(), small))
    return list(dict.fromkeys(ways))


def override_positions(text):
    for i, ch in enumerate(text):
        if (
            ch.isalpha()
            and ch.upper() != "I"
            and (not i or text[i - 1].lower() != ch.lower())
            and text[i + 1 : i + 2].lower() != ch.lower()
        ):
            yield i


def raise_ascenders(data, ratio):
    """The same font with b, d, f, h, k and l standing at ratio times the capital height.

    Cuts of one design differ in this between foundries. Only straight stems get longer.
    """
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.recordingPen import DecomposingRecordingPen
    from fontTools.pens.t2CharStringPen import T2CharStringPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    with TTFont(BytesIO(data)) as font:
        shapes, names = font.getGlyphSet(), font.getBestCmap()

        def top(ch):
            pen = BoundsPen(shapes)
            shapes[names[ord(ch)]].draw(pen)
            return pen.bounds[3]

        extra = round(ratio * top("H") - top("h"))
        if not 0 < extra < 0.2 * top("H"):
            raise ValueError("Unexpected ascender height")
        cut = top("x") + 0.2 * (top("h") - top("x"))
        new = {}
        for ch in "bdfhkl":
            name = names[ord(ch)]
            record = DecomposingRecordingPen(shapes)
            shapes[name].draw(record)
            moved = [(verb, tuple(q and (q[0], q[1] + extra * (q[1] > cut)) for q in points))
                     for verb, points in record.value]
            pen = T2CharStringPen(shapes[name].width, shapes) if "CFF " in font else TTGlyphPen(None)
            for verb, points in moved:
                getattr(pen, verb)(*points)
            new[name] = pen
        for name, pen in new.items():
            if "CFF " in font:
                table = font["CFF "].cff.topDictIndex[0].CharStrings
                old = table[name]
                table[name] = pen.getCharString(old.private, old.globalSubrs)
            else:
                font["glyf"][name] = pen.glyph()
        out = BytesIO()
        font.save(out)
        return out.getvalue()


def with_capitals(data):
    """The same font with its letters on the capital keys too, where it only has them on the small ones.

    Some comics fonts leave the capitals out. The keys give nothing, or a logo of the maker.
    """
    from string import ascii_lowercase, ascii_uppercase

    from fontTools.ttLib import TTFont

    with TTFont(BytesIO(data)) as font:
        names = font.getBestCmap() or {}
        if not all(ord(c) in names for c in ascii_lowercase) or len({names[ord(c)] for c in ascii_lowercase}) < 20:
            return data
        if len({names.get(ord(c)) for c in ascii_uppercase}) > 1:
            return data
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap.update({ord(c.upper()): names[ord(c)] for c in ascii_lowercase})
        out = BytesIO()
        font.save(out)
        return out.getvalue()


def three_faces(archive):
    """The family of any other archive, which holds exactly its upright, italic and bold italic."""
    from fontTools.ttLib import TTFont

    styles, found, families = ("Regular", "Italic", "Bold Italic"), {}, set()
    for info in archive.infolist():
        if not info.filename.lower().endswith((".ttf", ".otf")) or info.file_size > 4_000_000:
            continue
        with TTFont(BytesIO(archive.read(info))) as font:
            families.add(font["name"].getBestFamilyName())
            found[font["name"].getBestSubFamilyName()] = info.filename
    if len(families) != 1 or set(found) != set(styles):
        raise ValueError("A font archive needs the Regular, Italic and Bold Italic of one family")
    return families.pop(), styles, [found[s] for s in styles]


def _facts_cached(digest):
    try:
        return json.loads((FACTS / f"{digest}.json").read_text())
    except (OSError, ValueError):
        return None


def facts(data, digest=None):
    """What a font file says about itself, remembered on the disk. Reading its tables takes longer than drawing with it."""
    digest = digest or hashlib.sha256(data).hexdigest()
    hit = _facts_cached(digest)
    if hit is not None:
        return hit
    from fontTools.ttLib import TTFont

    whole = with_capitals(data)
    with TTFont(BytesIO(data)) as font:
        found = dict(family=font["name"].getBestFamilyName(), style=font["name"].getBestSubFamilyName(), complete=whole is data)
    with TTFont(BytesIO(whole)) as font:
        chars = []
        for k in sorted(font.getBestCmap()):
            if chars and chars[-1][1] == k - 1:
                chars[-1][1] = k
            else:
                chars.append([k, k])
        found.update(chars=chars, plain=not any(k in font for k in ("GSUB", "GPOS", "kern", "morx", "kerx")))
    keep_facts(data, found, digest)
    return found


def keep_facts(data, found, digest=None):
    try:
        FACTS.mkdir(parents=True, exist_ok=True)
        place = FACTS / f"{digest or hashlib.sha256(data).hexdigest()}.json"
        part = place.with_suffix(f".{os.getpid()}.part")
        part.write_text(json.dumps(found))
        part.replace(place)
    except OSError:
        pass


class Fonts:
    def __init__(self, path, ascender=None, digest=None):
        path = Path(path)
        self._path = path
        self._file = None
        self.known = {}
        self.alternates = path.suffix.lower() not in {".ttf", ".otf"}
        if not self.alternates:
            st = path.stat()
            if st.st_size > 4_000_000:
                raise ValueError("Oversized font")
            if not ascender:
                h0, data = (digest, None) if digest else _file_sha256(path, st)
                cached = _facts_cached(h0)
                if cached and cached.get("complete"):
                    self.known = cached
                    self.family, self.styles = cached["family"], (cached["style"],)
                    self.face_hashes = [h0]
                    self.digest = h0
                    self._file = data
                    self.faces = [ImageFont.truetype(str(path), SIZE)]
                    self.chars = [{chr(k) for first, last in cached["chars"] for k in range(first, last + 1)}]
                    self.plain = [cached["plain"]]
                    self.keep(4096)
                    return
                if data is None:
                    data = path.read_bytes()
                    h0 = hashlib.sha256(data).hexdigest()
            else:
                data = path.read_bytes()
                h0 = hashlib.sha256(data).hexdigest()
            raw = [data]
            self._file = data
            if not ascender:
                self.known = facts(raw[0], h0)
            if self.known:
                self.family, self.styles = self.known["family"], (self.known["style"],)
            else:
                from fontTools.ttLib import TTFont
                with TTFont(BytesIO(raw[0])) as font:
                    self.family = font["name"].getBestFamilyName()
                    self.styles = (font["name"].getBestSubFamilyName(),)
            self.face_hashes = [h0]
        else:
            with zipfile.ZipFile(path) as z:
                raw = []
                if "CCMeanwhile-Regular.ttf" in z.namelist():
                    self.family = "CC Meanwhile"
                    self.styles = ("Regular", "Italic", "Bold Italic")
                    paths = [
                        "CCMeanwhile-" + name.replace(" ", "") + ".ttf"
                        for name in self.styles
                    ]
                elif "CC Wild Words Roman.ttf" in z.namelist():
                    self.family = "CC Wild Words"
                    self.styles = FACES
                    paths = [f"CC Wild Words {face}.ttf" for face in FACES]
                else:
                    self.family, self.styles, paths = three_faces(z)
                for member in paths:
                    info = z.getinfo(member)
                    if info.file_size > 4_000_000:
                        raise ValueError("Oversized font")
                    raw.append(z.read(info))
            self.face_hashes = [hashlib.sha256(data).hexdigest() for data in raw]
        changed = False
        if not self.known.get("complete"):
            new_raw = [with_capitals(data) for data in raw]
            changed = any(a is not b for a, b in zip(raw, new_raw))
            raw = new_raw
        if ascender:
            raw = [raise_ascenders(data, ascender) for data in raw]
            changed = True
        self.digest = self.face_hashes[0] if (len(raw) == 1 and not changed) else hashlib.sha256(b"".join(raw)).hexdigest()
        self.faces = [ImageFont.truetype(BytesIO(data), SIZE) for data in raw]
        self.chars = []
        self.plain = []
        if self.known:
            self.chars.append({chr(k) for first, last in self.known["chars"] for k in range(first, last + 1)})
            self.plain.append(self.known["plain"])
        if not self.known:
            from fontTools.ttLib import TTFont
            for data in raw:
                with TTFont(BytesIO(data)) as font:
                    self.chars.append(set(map(chr, font.getBestCmap())))
                    self.plain.append(
                        not any(k in font for k in ("GSUB", "GPOS", "kern", "morx", "kerx"))
                    )
        self.keep(4096)

    @property
    def file(self):
        if self._file is None:
            self._file = self._path.read_bytes()
        return self._file

    def remembered(self, key, find):
        """A fact about the only face of this file which its letters have to be drawn for."""
        if not self.known:
            return find()
        if key not in self.known:
            self.known[key] = find()
            keep_facts(None, self.known, self.face_hashes[0])
        return self.known[key]

    def letter_ratios(self, face=0):
        """Lowercase-to-uppercase height ratios for 'aehmnorst', cached on disk for single-face fonts."""
        def measure():
            return [
                len(self.glyph_mask(face, c)[0]) / max(1, len(self.glyph_mask(face, c.upper())[0]))
                if c in self.chars[face] else None
                for c in "aehmnorst"
            ]
        return self.remembered("ratios", measure) if face == 0 and self.known else measure()

    def keep(self, words):
        """Remember every letter which was drawn, and so many of the words. Words would push the letters out."""
        self._letter_cache = {}
        self._word_cache = OrderedDict()
        self._word_limit = words
        self._bbox_cache = {}
        self._length_cache = {}
        self._ascii_tabs = {}

    def clear_caches(self):
        self._letter_cache.clear()
        self._word_cache.clear()
        self._bbox_cache.clear()
        self._length_cache.clear()
        self._ascii_tabs.clear()

    def _ensure_ascii_table(self, face, text):
        """Populate and return C-side pointers for all ASCII characters in text."""
        entry = self._ascii_tabs.get(face)
        if entry is None:
            ptrs = np.zeros(128, "u8")
            ws = np.zeros(128, "i4")
            hs = np.zeros(128, "i4")
            xs = np.zeros(128, "i4")
            ys = np.zeros(128, "i4")
            gxs = np.zeros(128, "i4")
            gys = np.zeros(128, "i4")
            gws = np.zeros(128, "i4")
            ghs = np.zeros(128, "i4")
            advs = np.zeros(128, "f8")
            loaded = bytearray(128)
            raw_ptrs = (
                ptrs.ctypes.data, ws.ctypes.data, hs.ctypes.data,
                xs.ctypes.data, ys.ctypes.data,
                gxs.ctypes.data, gys.ctypes.data, gws.ctypes.data, ghs.ctypes.data,
                advs.ctypes.data,
            )
            entry = (ptrs, ws, hs, xs, ys, gxs, gys, gws, ghs, advs, loaded, raw_ptrs)
            self._ascii_tabs[face] = entry
        ptrs, ws, hs, xs, ys, gxs, gys, gws, ghs, advs, loaded, raw_ptrs = entry
        for ch in text:
            code = ord(ch)
            if not loaded[code]:
                a, x, y, adv = self.glyph(face, ch)
                if a.size:
                    if not a.flags.c_contiguous or a.dtype != np.uint8:
                        a = np.ascontiguousarray(a, dtype="u1")
                        self._letter_cache[(face, ch)] = (a, x, y, adv)
                    gx, gy, gw, gh = self._glyph_bbox(face, ch, a)
                    ptrs[code] = a.__array_interface__["data"][0]
                    hs[code], ws[code] = a.shape
                    gxs[code], gys[code], gws[code], ghs[code] = gx, gy, gw, gh
                xs[code], ys[code], advs[code] = x, y, adv
                loaded[code] = 1
        return raw_ptrs

    def score_layout(self, face, text, bw, bh, lo, hi, dst_w, dst_h, ref, ref_norm, *, fixed5=1, sigma=0.7):
        """Fused layout + aspect check + INTER_AREA resize + blur + cosine; None if skipped."""
        if not set(text) <= self.chars[face]:
            return None
        if text.isascii() and len(text) <= 256 and native.library():
            raw_ptrs = self._ensure_ascii_table(face, text)
            score = native.shortlist_ascii(raw_ptrs, text.encode("ascii"), bw, bh, lo, hi,
                                           dst_w, dst_h, fixed5, sigma, ref, ref_norm)
            if score >= 0.0:
                return score
            if score == -1.0:
                return None
        tile = self.layout_tile(face, text, aspect=(bw, bh, lo, hi))
        if tile is None or not tile.size:
            return None
        stamp = cv2.resize(tile, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        if fixed5:
            return native.cosine_f32(cv2.GaussianBlur(stamp, (5, 5), .7).astype("f"), ref, ref_norm)
        return native.blur_cosine_u8(stamp, sigma, ref, ref_norm)

    def glyph(self, face, text):
        key = (face, text)
        if len(text) == 1:
            val = self._letter_cache.get(key)
            if val is None:
                val = self._glyph(face, text)
                self._letter_cache[key] = val
            return val
        cache = self._word_cache
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
            if val[3] is None:
                val = (val[0], val[1], val[2], self.faces[face].getlength(text))
                cache[key] = val
            return val
        val = self._glyph(face, text)
        cache[key] = val
        if len(cache) > self._word_limit:
            cache.popitem(last=False)
        return val

    def glyph_mask(self, face, text):
        """Like glyph(), but skips f.getlength(text) for multi-char runs whose advance is unused."""
        if len(text) == 1:
            return self.glyph(face, text)
        key = (face, text)
        cache = self._word_cache
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
            return val
        f = self.faces[face]
        mask, (x, y) = f.getmask2(text, mode="L", anchor="ls")
        arr = np.array(Image.Image()._new(mask)) if all(mask.size) else np.zeros(mask.size[::-1], "uint8")
        val = (arr, x, y, None)
        cache[key] = val
        if len(cache) > self._word_limit:
            cache.popitem(last=False)
        return val

    def _glyph_bbox(self, face, ch, a):
        if len(ch) == 1:
            key = (face, ch)
            box = self._bbox_cache.get(key)
            if box is None:
                box = cv2.boundingRect(a) if a.size else (0, 0, 0, 0)
                self._bbox_cache[key] = box
            return box
        return cv2.boundingRect(a) if a.size else (0, 0, 0, 0)

    def getlength(self, face, text):
        if not text:
            return 0.0
        f = self.faces[face]
        if isinstance(f, ImageFont.FreeTypeFont):
            if len(text) == 1:
                return self.glyph(face, text)[3]
            if self.plain[face] and text.isascii():
                return sum(round(self.glyph(face, ch)[3] * 64) for ch in text) / 64.0
        key = (face, id(f), text)
        val = self._length_cache.get(key)
        if val is None:
            val = f.getlength(text)
            if len(self._length_cache) >= 8192:
                self._length_cache.clear()
            self._length_cache[key] = val
        return val

    def _glyph(self, face, ch):
        f = self.faces[face]
        mask, (x, y) = f.getmask2(ch, mode="L", anchor="ls")
        return (
            # As an image it is copied in one go, and not pixel by pixel.
            np.array(Image.Image()._new(mask)) if all(mask.size) else np.zeros(mask.size[::-1], "uint8"),
            x,
            y,
            f.getlength(ch),
        )

    def _plain_word(self, face, text, *, aspect=None):
        """Exact Pillow getmask2 output (trimmed to ink, plus its origin and advance) for a plain ASCII run."""
        p64 = 0
        chunks = []
        tx0 = ty0 = 1 << 30
        tx1 = ty1 = -(1 << 30)
        for ch in text:
            a, x, y, adv = self.glyph(face, ch)
            a64 = round(adv * 64)
            if a.size:
                px = ((p64 + 32) >> 6) + x
                gx, gy, gw, gh = self._glyph_bbox(face, ch, a)
                if gw and gh:
                    if px + gx < tx0: tx0 = px + gx
                    if y + gy < ty0: ty0 = y + gy
                    if px + gx + gw > tx1: tx1 = px + gx + gw
                    if y + gy + gh > ty1: ty1 = y + gy + gh
                    chunks.append((a, px, y))
            p64 += a64
        if not chunks:
            return None, 0, 0, p64 / 64.0
        tw, th = tx1 - tx0, ty1 - ty0
        if aspect is not None:
            bw, bh, lo, hi = aspect
            if not lo < bw * th / (bh * tw) < hi:
                return None, 0, 0, p64 / 64.0
        tile = native.compose_tile([(a, px - tx0, py - ty0) for a, px, py in chunks], tw, th, mode=1)
        return tile, tx0, ty0, p64 / 64.0

    def shaped(self, face, text, space=1.0, *, aspect=None):
        """Shape complete runs with HarfBuzz. Never split a shaped word into letters."""
        if not text.strip() or not set(text) <= self.chars[face]:
            return None
        font = self.faces[face]
        if font.layout_engine != ImageFont.Layout.RAQM:
            raise RuntimeError(
                "OpenType lettering requires Pillow with libraqm support"
            )
        if space == 1.0:
            if self.plain[face] and text.isascii():
                tile, _, _, _ = self._plain_word(face, text, aspect=aspect)
                if tile is None:
                    return None
                return tile, [(tile, 0, 0)]
            mask = self.glyph_mask(face, text)[0]
            x, y, w, h = cv2.boundingRect(mask)
            if not w or not h:
                return None
            if aspect is not None:
                bw, bh, lo, hi = aspect
                if not lo < bw * h / (bh * w) < hi:
                    return None
            tile = mask[y : y + h, x : x + w]
            return tile, [(tile, 0, 0)]
        # Only adjust word spaces, keeping kerning and substitutions inside each run.
        return self._layout_runs(face, re.findall(r"[^ ]+| ", text), 0.0, space, aspect=aspect)

    def layout(self, face, text, tracking=0.0, space=1.0, *, aspect=None):
        if not set(text) <= self.chars[face]:
            return None
        return self._layout_runs(face, text, tracking, space, aspect=aspect)

    def layout_tile(self, face, text, *, aspect=None):
        """Tight raster tile only (no chunk list), skipping compositing if aspect ratio fails."""
        if not set(text) <= self.chars[face]:
            return None
        pen = 0.0
        chunks = []
        tx0 = ty0 = 1 << 30
        tx1 = ty1 = -(1 << 30)
        for ch in text:
            a, x, y, advance = self.glyph(face, ch)
            if ch != " ":
                gx, gy, gw, gh = self._glyph_bbox(face, ch, a)
                if gw and gh:
                    px = round(pen + x)
                    if px + gx < tx0: tx0 = px + gx
                    if y + gy < ty0: ty0 = y + gy
                    if px + gx + gw > tx1: tx1 = px + gx + gw
                    if y + gy + gh > ty1: ty1 = y + gy + gh
                    chunks.append((a, px, y))
            pen += advance
        if not chunks:
            return None
        tw, th = tx1 - tx0, ty1 - ty0
        if aspect is not None:
            bw, bh, lo, hi = aspect
            if not lo < bw * th / (bh * tw) < hi:
                return None
        return native.compose_tile([(a, px - tx0, py - ty0) for a, px, py in chunks], tw, th, mode=0)

    def _layout_runs(self, face, text, tracking, space, *, apostrophe_gap=0, dots_gap=0, aspect=None):
        pen = 0.0
        chunks = []
        tx0 = ty0 = 1 << 30
        tx1 = ty1 = -(1 << 30)
        for ch in text:
            a, x, y, advance = self.glyph(face, ch)
            gx, gy, gw, gh = self._glyph_bbox(face, ch, a) if ch != " " else (0, 0, 0, 0)
            if ch == "'":
                pen += apostrophe_gap
                advance += apostrophe_gap
            if ch == ".":
                pen += dots_gap * advance
            if ch != " ":
                px = round(pen + x)
                chunks.append((a, px, y))
                if gw and gh:
                    if px + gx < tx0: tx0 = px + gx
                    if y + gy < ty0: ty0 = y + gy
                    if px + gx + gw > tx1: tx1 = px + gx + gw
                    if y + gy + gh > ty1: ty1 = y + gy + gh
            pen += (advance * space if ch == " " else advance) + tracking
        if not chunks:
            return None
        if tx1 <= tx0 or ty1 <= ty0:
            if aspect is not None:
                return None
            x0 = min(x for a, x, y in chunks)
            y0 = min(y for a, x, y in chunks)
            return np.zeros((0, 0), np.uint8), [(a, i - x0, j - y0) for a, i, j in chunks]
        tw, th = tx1 - tx0, ty1 - ty0
        if aspect is not None:
            bw, bh, lo, hi = aspect
            if not lo < bw * th / (bh * tw) < hi:
                return None
        tile = native.compose_tile([(a, px - tx0, py - ty0) for a, px, py in chunks if a.size], tw, th, mode=0)
        return tile, [(a, i - tx0, j - ty0) for a, i, j in chunks]


def style_net():
    from torch import nn

    layers = []
    for a, b in [(1, 16), (16, 32), (32, 48)]:
        layers.extend(
            [
                nn.Conv2d(a, b, 3, padding=1),
                nn.BatchNorm2d(b),
                nn.SiLU(),
                nn.MaxPool2d(2),
            ]
        )
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 4)
    )


def strip(a):
    """Normalize cap height without stretching a short line."""
    w = max(1, round(26 * a.shape[1] / len(a)))
    b = cv2.resize(
        a, (w, 26), interpolation=cv2.INTER_AREA if len(a) > 26 else cv2.INTER_LINEAR
    )
    out = np.zeros((32, 128), np.uint8)
    start = max(0, (w - 128) // 2)
    out[3:29, : min(w, 128)] = b[:, start : start + 128]
    return out


def cosine(a, b):
    return native.cosine_f32(a, b)


def render(layout, shape, box, offsets=None):
    """Rasterize at four times the destination resolution, then integrate coverage."""
    tile, glyphs = layout
    x, y, w, h = box
    sx, sy = w / tile.shape[1], h / len(tile)
    scale = 4
    ch, cw = shape[0] * scale, shape[1] * scale
    placed = []
    min_i, min_j, max_i, max_j = cw, ch, 0, 0
    for idx, (a, left, top) in enumerate(glyphs):
        dx, dy = offsets[idx] if offsets is not None else (0, 0)
        i, j = round((x + left * sx + dx) * scale), round((y + top * sy + dy) * scale)
        iw, ih = (
            max(1, round(a.shape[1] * sx * scale)),
            max(1, round(len(a) * sy * scale)),
        )
        if i < 0 or j < 0 or j + ih > ch or i + iw > cw:
            return None, None
        placed.append((a, i, j, iw, ih))
        if i < min_i: min_i = i
        if j < min_j: min_j = j
        if i + iw > max_i: max_i = i + iw
        if j + ih > max_j: max_j = j + ih
    out = np.zeros(shape, np.uint8)
    if not placed:
        return out, []
    # Only rasterize and shrink the 4x block covering the drawn glyphs.
    x0, y0 = (min_i // scale) * scale, (min_j // scale) * scale
    x1, y1 = ((max_i + scale - 1) // scale) * scale, ((max_j + scale - 1) // scale) * scale
    out_view = out[y0 // scale : y1 // scale, x0 // scale : x1 // scale]
    if not native.render_glyphs_u8(placed, x0, y0, x1 - x0, y1 - y0, out_view):
        canvas = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for a, i, j, iw, ih in placed:
            patch = cv2.resize(a, (iw, ih), interpolation=cv2.INTER_AREA)
            target = canvas[j - y0 : j - y0 + ih, i - x0 : i - x0 + iw]
            np.maximum(patch, target, out=target)
        native.shrink4_u8(canvas, out_view)
    return out, []


_align_ref_cache = OrderedDict()


def _ref_prep(ref):
    key = (ref.shape, ref.tobytes())
    hit = _align_ref_cache.get(key)
    if hit is not None:
        _align_ref_cache.move_to_end(key)
        return hit
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref > 127).astype("uint8"))
    order = np.argsort(stats[1:, 0]) + 1 if n > 1 else np.empty(0, int)
    large = cv2.resize(ref.astype("f"), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    hit = (n, labels, stats, order, large)
    _align_ref_cache[key] = hit
    if len(_align_ref_cache) > 8:
        _align_ref_cache.popitem(last=False)
    return hit


_align_tile_cache = OrderedDict()
_penalty_cache = {}


def _tile_cc(tile):
    key = (id(tile), tile.shape)
    hit = _align_tile_cache.get(key)
    if hit is not None and hit[0] is tile:
        _align_tile_cache.move_to_end(key)
        return hit[1]
    n, labels, stats = native.cc_stats_u8(tile, 1, connectivity=8)
    order = np.argsort(stats[1:, 0]) + 1 if n > 1 else np.empty(0, int)
    res = (n, labels, stats, order)
    _align_tile_cache[key] = (tile, res)
    if len(_align_tile_cache) > 64:
        _align_tile_cache.popitem(last=False)
    return res


def _penalty_grid(search):
    grid = _penalty_cache.get(search)
    if grid is None:
        p = np.arange(-search, search + 1) ** 2
        grid = 0.035 * (p[:, None] + p[None, :]) / max(1, search**2)
        _penalty_cache[search] = grid
    return grid


def align_clusters(layout, text, params, ref, sigma):
    """Translate isolated ink in the shaped mask only when scan spacing warrants it."""
    tile = layout[0]
    chars = text.replace(" ", "")
    if not re.fullmatch(r"[A-Za-z.,'-]+", chars):
        return None

    tn, tlabels, tstats, torder = _tile_cc(tile)
    if tn != len(chars) + 1:
        return None
    src = (tlabels, tstats, torder)
    rn, rlabels, rstats, rorder, large = _ref_prep(ref)
    dst = (rlabels, rstats, rorder) if rn == len(chars) + 1 else None
    x, y, w, h = params
    sx, sy = w / tile.shape[1], h / len(tile)
    chunks = []
    shifts = []
    for pos, a in enumerate(src[2]):
        u, v, c, r, _ = map(int, src[1][a])
        dx = dy = 0.0
        if dst:
            b = dst[2][pos]
            i, j, c2, r2, _ = map(int, dst[1][b])
            if abs(c * sx - c2) > max(2, h * 0.18) or abs(r * sy - r2) > max(
                2, h * 0.18
            ):
                return None
            dx = float(i + c2 / 2 - x - (u + c / 2) * sx)
            dy = float(j + r2 / 2 - y - (v + r / 2) * sy)
            if abs(dx) > min(4, h * 0.16) or abs(dy) > min(2, h * 0.09):
                return None
        patch = np.where(
            src[0][v : v + r, u : u + c] == a, tile[v : v + r, u : u + c], 0
        )
        # Refine bounded translations against the scan at subpixel precision.
        sw, sh = max(1, round(3 * c * sx)), max(1, round(3 * r * sy))
        xx, yy = round(3 * (x + u * sx + dx)), round(3 * (y + v * sy + dy))
        search = 3 if dst else min(9, round(h * 0.35))
        border = 3 + search
        if (
            min(xx, yy) >= border
            and yy + sh + border <= len(large)
            and xx + sw + border <= large.shape[1]
        ):
            q = native.resize_area_u8(patch, sw, sh)
            q = cv2.GaussianBlur(np.pad(q.astype("f"), 3), (0, 0), sigma * 3)
            roi = large[yy - border : yy + sh + border, xx - border : xx + sw + border]
            corr = cv2.matchTemplate(roi, q, cv2.TM_CCORR)
            corr -= corr.max() * _penalty_grid(search)
            _, _, _, (px, py) = cv2.minMaxLoc(corr)
            dx, dy = (
                float((xx + px - search) / 3 - x - u * sx),
                float((yy + py - search) / 3 - y - v * sy),
            )
        chunks.append((patch, u, v))
        shifts.append((dx, dy))
    # Keep repeated-letter ligatures rigid, even if the ink is disconnected.
    pos = 0
    for word in text.split(" "):
        for match in re.finditer(r"([A-Za-z])\1+", word):
            l, r = pos + match.start(), pos + match.end()
            shifts[l:r] = [tuple(map(float, np.mean(shifts[l:r], axis=0)))] * (r - l)
        pos += len(word)
    a, _ = render((tile, chunks), ref.shape, params, shifts)
    return a, shifts


def stroke_alternate(fonts, face, text, layout, params, guide, target, ink, sigma, aligned, passes):
    """Retry one conflicting form after registration, keeping the scan geometry fixed."""
    import visual_qa as qa

    positions = [i for i, ch in enumerate(text) if ch != " "]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    if n != len(positions) + 1:
        return None
    draw = aligned > 127
    difference = (draw & ~qa.grow(ink, 1)) | (ink & ~qa.grow(draw, 1))
    # Require a single identifiable letter with a substantial unsupported
    # stroke. Do not vary sequences, ligatures, or adjacent repeated forms.
    if difference.sum() < 4:
        return None
    _, fragments, boxes, _ = cv2.connectedComponentsWithStats(difference.astype("uint8"))
    substantial = boxes[:, 4] >= 4
    substantial[0] = False
    if not substantial.any():
        return None
    conflict = substantial[fragments]
    nearby = qa.grow(conflict, 3)
    # Assign ink to its own component, not to a neighbouring italic stroke
    # that happens to lie inside the comparison margin.
    count, printed, boxes, _ = cv2.connectedComponentsWithStats(draw.astype("uint8"))
    if count != n:
        return None
    ordered = np.argsort(stats[1:, 0]) + 1
    rendered = np.argsort(boxes[1:, 0]) + 1
    missing = np.bincount(labels[conflict], minlength=n)[ordered]
    extra = np.bincount(printed[conflict], minlength=n)[rendered]
    hits = np.flatnonzero(missing + extra)
    if len(hits) != 1:
        return None
    idx = ordered[hits[0]]
    i = positions[hits[0]]
    if i not in override_positions(text) or text[i].swapcase() not in fonts.chars[face]:
        return None
    changed = text[:i] + text[i].swapcase() + text[i+1:]
    candidate = layout(changed)
    if candidate is None:
        return None
    adjusted = align_clusters(candidate, changed, params, guide, sigma)
    if not adjusted or adjusted[0] is None or not passes(adjusted[0]):
        return None
    # The conflicting stroke, whole letter and complete run must all improve.
    before, after = [cv2.GaussianBlur(a.astype("f"), (0, 0), sigma)
                     for a in (aligned, adjusted[0])]
    for zone, minimum, gain in ((nearby, .96, .035), (qa.grow(labels == idx, 2), .96, .01)):
        score = cosine(after[zone], target[zone])
        if score < minimum or score < cosine(before[zone], target[zone]) + gain:
            return None
    if cosine(after, target) < max(.97, cosine(before, target) + .002):
        return None
    return adjusted[0], adjusted[1], changed, i


def conflicting_forms(fonts, face, variants, ink, ref):
    """Find contrary evidence before line scaling, without changing any outlines."""
    if ink is None or not re.fullmatch(r"[a-zA-Z .,'-]+", variants):
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    positions = [i for i, c in enumerate(variants) if c != " "]
    if n != len(positions) + 1:
        return []
    indices = dict(zip(positions, np.argsort(stats[1:, 0]) + 1))
    result = []
    for i in override_positions(variants):
        idx = indices[i]
        x, y, w, h, _ = map(int, stats[idx])
        if h < 14 or w < 5:
            continue
        ch = variants[i]
        if ch.swapcase() not in fonts.chars[face]:
            continue
        patch = ref[y : y + h, x : x + w].astype("f")
        patch[(labels[y : y + h, x : x + w] != idx) & (patch > 127)] = 0
        values = []
        for c in (ch, ch.swapcase()):
            glyph = fonts.glyph(face, c)[0]
            l, t, u, v = cv2.boundingRect(glyph)
            if not u or not v:
                break
            im = cv2.resize(
                glyph[t : t + v, l : l + u], (w, h), interpolation=cv2.INTER_AREA
            )
            blurred = cv2.GaussianBlur(
                np.pad(im.astype("f"), 4), (0, 0), max(0.65, min(1.5, h * 0.045))
            )
            values.append(cosine(blurred[4:-4, 4:-4], patch))
        if len(values) == 2 and values[1] > 0.965 and values[1] - values[0] > 0.035:
            result.append(i)
    return result


class Typesetter:
    def __init__(
        self, font_zip, weights=None, device=None, *, series="", profiles=None, inventory=None,
        dialogue_only=False,
    ):
        self.fonts = Fonts(font_zip)
        self.series = series_key(series)
        if profiles is None:
            profiles = json.loads(
                Path(__file__)
                .with_name("models")
                .joinpath("letterforms.json")
                .read_text()
            )
        self.preferences = [
            profiles.get(self.series, {}).get(key) for key in self.fonts.face_hashes
        ]
        # An audited series may have a usable all-caps face without enough
        # observations to favor either key set. Compare complete runs in both.
        self.try_forms = self.fonts.alternates or (
            bool(self.series)
            and all(
                all(
                    r is not None and 0.82 <= r <= 1.18
                    for r in self.fonts.letter_ratios(i)
                )
                for i in range(len(self.fonts.faces))
            )
        )
        self.search = None
        if inventory is not None:
            from font_search import FontSearch
            self.search = FontSearch(inventory, self, profiles, dialogue_only=dialogue_only)
        self.model = None
        if weights and len(self.fonts.faces) != 3:
            raise ValueError("Style weights require a three-face archive")
        if weights:
            import torch

            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            data = torch.load(weights, weights_only=True, map_location="cpu")
            if data["digest"] != self.fonts.digest:
                raise ValueError(
                    "Style model was trained with a different font archive"
                )
            self.model = style_net()
            self.model.load_state_dict(data["model"])
            self.model.to(self.device).eval()

    def predict(self, tiles):
        if self.model is None or not tiles:
            return [(0, 0.05)] * len(tiles)
        import torch

        with torch.inference_mode():
            data = (
                torch.as_tensor(np.stack(tiles), device=self.device)[:, None].float()
                / 255
            )
            out = self.model(data).cpu().numpy()
        return [
            (int(p[:3].argmax()), float(np.clip(p[3] / 20, 0.018, 0.085))) for p in out
        ]

    def fit(self, text, ref, box, style, blur, ink=None, **more):
        """The text set so that it looks like ref, as (coverage, what was found), or None. fits_ahead() may have it already."""
        if _fitted is None:
            return self._fit(text, ref, box, style, blur, ink, **more)
        key = (id(self), text, ref.shape, ref.tobytes(), tuple(box), style, blur,
               None if ink is None else ink.tobytes(), tuple(sorted(more.items())))
        if key not in _fitted:
            _fitted[key] = self._fit(text, ref, box, style, blur, ink, **more)
        return copy.deepcopy(_fitted[key])  # Whoever gets it may change it.

    @staticmethod
    def forget_fits():
        global _fitted
        _fitted = None

    def fits_ahead(self, rows):
        """Try the fonts for many lines in several processes. apply() then goes through the lines in their order, and
        finds the results there. rows are the arguments of FontSearch.select()."""
        global _fitted
        _fitted = {}
        workers = min(LINE_WORKERS, len(rows) // 12)
        if workers < 2 or _free_memory() < LINE_MEMORY:
            return
        context = multiprocessing.get_context("fork")
        turn, lines = context.Value("i", 0), [context.Pipe(duplex=False) for _ in range(workers)]

        def work(line):
            while True:
                with turn.get_lock():
                    k, turn.value = turn.value, turn.value + 1
                if k >= len(rows):
                    break
                self.search.select(self, *rows[k])
            line.send_bytes(pickle.dumps(_fitted, protocol=5))
            line.close()

        running = [context.Process(target=work, args=(there,)) for _, there in lines]
        for p in running:
            p.start()
        for here, there in lines:
            there.close()
        for here, _ in lines:
            try:
                _fitted.update(pickle.loads(here.recv_bytes()))
            except EOFError:
                pass  # That one died. What it would have found is worked out again.
        for p in running:
            p.join()

    def _fit(self, text, ref, box, style, blur, ink=None, *, refine_spacing=False,
             only_face=None, alternate=None, variant=None):
        x, y, w, h = box
        sigma = max(0.5, min(1.8, h * blur))
        target = ref.astype("f")
        target_norm = float(np.sum(target * target))
        best = None
        # Predict the likely face first. Still compare other outlines if
        # the predicted one cannot explain the original printed pixels.
        faces = dict.fromkeys([style, *range(len(self.fonts.faces))])

        def lay(face, text, space, tracking, dots, aspect=None):
            if dots:
                return self.fonts._layout_runs(face, re.findall(r"\.|[^ .]+| ", text), 0.0, space,
                                               dots_gap=dots, aspect=aspect)
            return (self.fonts.layout(face, text, tracking, space, aspect=aspect) if tracking
                    else self.fonts.shaped(face, text, space, aspect=aspect))

        candidates = [(f, False) for f in (faces if only_face is None else [only_face])]
        # Letterers space an ellipsis by hand. Try that once nothing else fits.
        if self.search and re.search(r"[A-Za-z]\.\.\.$", text):
            candidates += [(f, True) for f, _ in candidates]
        tmp = np.zeros_like(ref)
        aspect = (w, h, 0.67, 1.39)
        for face, wide_dots in candidates:
            if wide_dots and best and best[0] >= 0.75:
                break
            profile = self.preferences[face]
            preferred = profile and profile["form"] == "alternate"
            choices = [form_text(text, preferred)]
            if variant is not None:
                choices = [variant]
            elif alternate is not None:
                choices = [form_text(text, alternate)]
            elif not profile and self.try_forms:
                choices.append(form_text(text, True))
            for typed in choices:
                options = [(1.0, 0)]
                if " " in text:
                    options.extend([(0.85, 0), (1.15, 0)])
                # Legacy fonts without shaping or kerning tables can use uniform tracking.
                if self.fonts.plain[face] and not profile:
                    options.extend((1.0, t) for t in (-3, 3, 6, -6))
                if refine_spacing:
                    # Positive tracking can separate touching italic outlines.
                    # Never split a run with kerning or shaping tables.
                    spaces = (1., .85, 1.15, 1.3, 1.5, 1.75) if " " in text else (1.,)
                    tracking_steps = (0, 2, 3, 5, 7, 8) if self.fonts.plain[face] else (0,)
                    options = [(space, step) for step in tracking_steps for space in spaces]
                if wide_dots:
                    options = [(space, 0, dots) for space in ((0.7, 0.85, 1.0) if " " in text else (1.0,))
                               for dots in (0.3, 0.6, 0.9)]
                for space, tracking, *more in options:
                    dots = more[0] if more else 0
                    layout = lay(face, typed, space, tracking, dots, aspect=aspect)
                    if layout is None:
                        continue
                    tile = layout[0]
                    score = native.score_tile_box(tile, x, y, w, h, sigma, target, target_norm, tmp)
                    if not best or score > best[0]:
                        best = (score, face, space, tracking, layout, typed, dots)
            if not self.search and best and best[0] > 0.963:
                break
        if not best or best[0] < 0.75:
            return None
        score, face, space, tracking, layout, variants, dots = best
        # Fit the line geometry against the blurred English reference.
        params = native.fit_box(layout[0], target, sigma, target_norm, box)
        if params is None:
            params = np.array(box, dtype="f")
            tile0 = layout[0]
            th0, tw0 = tile0.shape
            H_ref, W_ref = ref.shape
            reach = (int(round(max(0.3, float(sigma)) * 8 + 1)) | 1) // 2
            use_sub = native.library() is not None

            @functools.cache
            def likeness(p):
                p = np.frombuffer(p, "f")
                sx, sy = float(p[2]) / tw0, float(p[3]) / th0
                tx = float(p[0]) + 0.5 * sx - 0.5
                ty = float(p[1]) + 0.5 * sy - 0.5
                if use_sub:
                    # Warp & blur only on the 8-aligned 2*reach-padded bbox of the warped tile; outside is 0.
                    ix0 = int(np.floor(float(p[0]) - 2.0))
                    ix1 = int(np.ceil(float(p[0] + p[2]) + 2.0))
                    iy0 = int(np.floor(float(p[1]) - 2.0))
                    iy1 = int(np.ceil(float(p[1] + p[3]) + 2.0))
                    px0 = max(0, (ix0 - 2 * reach) & ~7)
                    px1 = min(W_ref, ix1 + 2 * reach + 8)
                    py0 = max(0, iy0 - 2 * reach)
                    py1 = min(H_ref, iy1 + 2 * reach)
                    if px1 > px0 and py1 > py0 and (py1 - py0) * (px1 - px0) < H_ref * W_ref:
                        mat = np.float32([[sx, 0, tx - px0], [0, sy, ty - py0]])
                        sub = cv2.warpAffine(tile0, mat, (px1 - px0, py1 - py0))
                        sub = cv2.GaussianBlur(sub.astype("f"), (0, 0), sigma)
                        by0, by1 = max(0, iy0 - reach), min(H_ref, iy1 + reach)
                        bx0, bx1 = max(0, ix0 - reach), min(W_ref, ix1 + reach)
                        if by1 > by0 and bx1 > bx0:
                            return native.cosine_sub_f32(
                                sub[by0 - py0 : by1 - py0, bx0 - px0 : bx1 - px0],
                                target, by0, by1, bx0, bx1, target_norm,
                            )
                        return 0.0
                mat = np.float32([[sx, 0, tx], [0, sy, ty]])
                a = cv2.warpAffine(tile0, mat, (W_ref, H_ref))
                return native.cosine_f32(cv2.GaussianBlur(a.astype("f"), (0, 0), sigma), target, target_norm)

            def estimate(p):
                return likeness(p.tobytes())  # Every axis asks again for the place where the last one ended.

            for step in (1.0, 0.5, 0.25):
                for axis in (0, 2, 1, 3):
                    changes = np.zeros((3, 4), "f")
                    changes[:, axis] = [-step, 0, step]
                    if axis >= 2:
                        changes[:, axis - 2] = -0.5 * changes[:, axis]
                    params = max(params + changes, key=estimate)
        a, _ = render(layout, ref.shape, params)
        if a is None:
            return None

        def quality(coverage):
            return native.blur_cosine_u8(coverage, sigma, target, target_norm)

        # Test an exception by reshaping the whole line. A local win alone can
        # move the rest of a word, so require both local and global improvement.
        overrides = []
        if self.try_forms or self.preferences[face]:
            current = quality(a)
            for i in override_positions(variants):
                if current < 0.87 or current > 0.995:
                    break
                changed = variants[:i] + variants[i].swapcase() + variants[i + 1 :]
                candidate = lay(face, changed, space, tracking, dots)
                if candidate is None:
                    continue
                trial, _ = render(candidate, ref.shape, params)
                if trial is None:
                    continue
                trial_q = quality(trial)
                gain = trial_q - current
                if gain < 0.025 / len(variants):
                    continue
                left = self.fonts.getlength(face, variants[:i])
                advance = self.fonts.getlength(face, variants[i])
                total_len = self.fonts.getlength(face, variants)
                centre = x + w * (left + advance * 0.5) / total_len
                radius = max(3, w * 0.5 * advance / total_len)
                sl = np.s_[:, max(0, round(centre - radius)) : round(centre + radius)]

                def local(mask, sl=sl):
                    return cosine(
                        cv2.GaussianBlur(mask.astype("f"), (0, 0), sigma)[sl],
                        target[sl],
                    )

                if local(trial) >= 0.96 and local(trial) - local(a) >= 0.035:
                    layout = candidate
                    overrides.append(i)
                    a, variants, current = trial, changed, trial_q
        offsets = []
        guide = ref if ink is None else np.where(ink, ref, np.minimum(ref, 127))
        aligned = align_clusters(layout, variants, params, guide, sigma)

        def passes(mask):
            draw = mask > 127
            return ink is None or (
                covered(ink, draw) and covered(draw, ink) and faithful(ink, draw)
            )

        if (
            aligned
            and aligned[0] is not None
            and passes(aligned[0])
            and (quality(aligned[0]) > quality(a) + 0.002 or not passes(a))
        ):
            a, offsets = aligned
        if self.preferences[face]:
            extra = [
                i
                for i in conflicting_forms(self.fonts, face, variants, ink, ref)
                if i not in overrides
            ]
            if extra:
                changed = "".join(
                    c.swapcase() if i in extra else c for i, c in enumerate(variants)
                )
                candidate = lay(face, changed, space, tracking, dots)
                if candidate is not None:
                    direct, _ = render(candidate, ref.shape, params)
                    adjusted = align_clusters(candidate, changed, params, guide, sigma)
                    for option in ((direct, []), adjusted):
                        if (
                            option
                            and option[0] is not None
                            and quality(option[0]) > quality(a) + 0.002
                            and passes(option[0])
                        ):
                            a, offsets = option
                            variants = changed
                            overrides = sorted(set(overrides + extra))
        blur_values = (sigma, 0.75, 1.0, 1.25, 1.5, 1.75)
        def scan_score(mask):
            return native.scan_score_u8(mask, blur_values, target, target_norm)

        similarity, blur_px = scan_score(a)
        stroke_override = None
        if (self.preferences[face] and ink is not None and not overrides and aligned
                and aligned[0] is not None and quality(aligned[0]) >= .90
                and (similarity < .94 or not passes(a))):
            def reshape(changed):
                return lay(face, changed, space, tracking, dots)

            # Estimate the scan blur on the original form, before trying
            # an alternate. Compare both forms at that same resolution.
            original_score, measured = scan_score(aligned[0])
            alternative = None
            if original_score >= .94:
                alternative = stroke_alternate(self.fonts, face, variants, reshape, params,
                                               guide, target, ink, measured, aligned[0], passes)
            if alternative and quality(alternative[0]) > quality(a) + .002:
                a, offsets, variants, stroke_override = alternative
                overrides = [stroke_override]
                similarity, blur_px = scan_score(a)
        apostrophe_gap, chosen = 0, None
        # A kerned apostrophe can touch a capital in the font but be
        # separate in the scan. Keep the runs on each side fully shaped.
        if (ink is not None and not tracking and not dots and not overrides and similarity >= .90
                and variants.count("'") == 1 and re.search("[a-zA-Z]'[a-zA-Z]", variants)
                and not passes(a) and separate_apostrophe(ink, variants)):
            runs = re.findall(r"[^ ']+|[ ']", variants)
            for gap in (2, 4, 6):
                spaced = self.fonts._layout_runs(face, runs, 0., space, apostrophe_gap=gap)
                if spaced is None:
                    continue
                option = align_clusters(spaced, variants, params, guide, sigma)
                if not option or option[0] is None or not passes(option[0]):
                    continue
                score, measured = scan_score(option[0])
                if score >= .975 and score > similarity + .002:
                    a, offsets = option
                    similarity, blur_px, apostrophe_gap = score, measured, gap
        # A letterer types a name or the start of a sentence with one key of each kind. The rough
        # comparison above cannot tell these apart. They only matter where the line fits a bit loosely.
        if (variant is None and alternate is None and self.try_forms and not self.preferences[face]
                and .9 <= similarity < TYPED_LOOSELY):
            for other in typed_forms(text):
                if other == variants:
                    continue
                option = self.fit(text, ref, box, face, blur, ink, refine_spacing=refine_spacing,
                                  only_face=face, variant=other)
                if (option and option[1]["score"] > similarity + .003
                        and (passes(option[0]) or not passes(a))):
                    chosen, a, similarity = option, option[0], option[1]["score"]
            if chosen:
                return chosen
        return a, {
            "apostrophe_gap": apostrophe_gap,
            "series": self.series,
            "preference": self.preferences[face],
            "override_positions": overrides,
            "stroke_override": stroke_override,
            "shaping": "plain tracking" if tracking else "raqm",
            "tracking": tracking,
            "dots_gap": dots,
            "offsets": offsets,
            "space_scale": space,
            "blur_px": blur_px,
            "family": self.fonts.family,
            "face": self.fonts.styles[face],
            "glyphs": variants,
            "score": round(similarity, 5),
            "bounds": params.tolist(),
        }

    def closer(self, result, target, box, blur, ink):
        """The same font typed another way or fitted from another box, where a line fits a bit loosely
        and that is much better.

        A series prefers one form of each letter, but its names and shouts can start with the other.
        A short line can have been taken for another weight of the font. The box around the print
        can be off by more than a fit moves. Returns the better ones, the best first, with one in
        the style it had among them, as another style can turn out not to cover the print.
        """
        info = result[1]
        engines = [self, *(e for e, _ in self.search.faces)] if self.search else [self]
        styles = [(e, k) for e in engines if e.fonts.family == info["family"] for k in range(len(e.fonts.styles))]
        own = next(((e, k) for e, k in styles if e.fonts.styles[k] == info["face"]), None)
        if not own or not .9 <= info["score"] < TYPED_LOOSELY:
            return []
        text = "".join(c if c == "i" else c.upper() for c in info["glyphs"])
        x, y, w, h = box
        found = []
        for engine, face in [own, *(k for k in styles if k != own)]:
            if (engine, face) != own and not engine.try_forms and not engine.preferences[face]:
                continue
            best, needed = None, info["score"] + (.003 if (engine, face) == own else .006)
            forms = typed_forms(text) if engine.try_forms or engine.preferences[face] else [info["glyphs"]]
            for typed in dict.fromkeys([*forms, info["glyphs"]]):
                option = engine.fit(text, target, box, face, blur, ink, only_face=face, variant=typed)
                if option and (not best or option[1]["score"] > best[1]["score"]):
                    best = option
            if not best or best[1]["score"] < info["score"] - .01:
                continue
            typed = best[1]["glyphs"]
            for dx, dy, dw, dh in ((0, -2, 0, 2), (0, 0, 0, 2), (0, 2, 0, -2), (0, 0, 0, -2),
                                   (-3, 0, 3, 0), (0, 0, 3, 0), (3, 0, -3, 0), (0, 0, -3, 0)):
                start = max(0, x + dx), max(0, y + dy), w + dw, h + dh
                if (min(start[2:]) < 8 or start[0] + start[2] > target.shape[1]
                        or start[1] + start[3] > target.shape[0]):
                    continue
                option = engine.fit(typed, target, start, face, blur, ink, only_face=face, variant=typed)
                if option and option[1]["score"] > best[1]["score"]:
                    best = option
            if best[1]["score"] > needed:
                found.append((best[1]["score"] - needed, best))
        return [best for _, best in sorted(found, key=lambda f: -f[0])]

    def apply(self, ref, image, lines, allowed, *, contours=None, reader=None):
        """Use original OCR and aligned English pixels as independent constraints."""
        import visual_qa as qa

        records = []
        pending = []
        isolated = set()
        screened = {}
        original = lines = list(lines)
        # A transcript which a second engine credibly contradicts stays a scan.
        verdicts = reader(ref, lines) if reader else {}
        disputed = [(k, read) for k, (verdict, read) in verdicts.items() if verdict == "disputed"]
        blocked = {k for k, _ in disputed}
        lines = [line for line in lines if (line[0], *line[1]) not in blocked]
        # A question mark read as a letter is certain from its dot. Use it.
        marks = {k: read for k, read in disputed if read == k[0][:-1] + "?"}
        lines += [(marks[k], box, poly, height) for text, box, poly, height in original
                  if (k := (text, *box)) in marks]
        reserved_records, dialogue_rejects = [], []
        owned = np.zeros_like(ref, bool)
        if self.search and contours is not None and self.search.dialogue:
            import block_type
            lines, dialogue_rejects = block_type.set_dialogue(
                self, ref, image, lines, reserved_records, allowed, owned)
        seen = set()
        for text, (x, y, u, v), poly, height in lines:
            key = (text, x, y, u, v)
            if key in seen:
                continue
            seen.add(key)
            token = normalize(text)
            if self.search:
                token = self.search.transcript(text, token)
            elif not self.try_forms and not any(self.preferences):
                token = token.upper()
            if not 2 <= len(token) <= 42 or not 11 <= height <= 88 or u - x < v - y:
                continue
            if not self.search and (not re.search("[A-Z]", token) or not set(token) <= self.fonts.chars[0]):
                continue
            if partial_word(text, (x, y, u, v), lines):
                continue
            sl = np.s_[y:v, x:u]
            g = ref[sl]
            sample = qa.glyphs(g, poly, height)
            if sample is None and self.search:
                sample = isolated_letters(g, poly, height, text)
                if sample is not None:
                    isolated.add(key)
            if sample is None:
                continue
            ink = sample[0]
            a, b, w, h = cv2.boundingRect(ink.view("uint8"))
            if h < 10 or h > 1.4 * height or not allowed[sl][ink].all():
                continue
            visible = text.replace(" ", "")
            if (self.search and len(sample[2]) > len(visible)
                    and (re.fullmatch("[A-Z]{5,}", text)
                         or (len(visible) >= 6 and re.fullmatch(r"[A-Z]+(?: [A-Z]+)*\.", text)))):
                screened[key] = poly
            target = np.where(qa.grow(ink, 2), 255 - g, 0).astype("uint8")
            pending.append(
                (
                    text,
                    token,
                    sl,
                    sample,
                    height,
                    target,
                    (a, b, w, h),
                    strip(target[b : b + h, a : a + w]),
                )
            )
        # Prefer complete OCR lines over overlapping fragments.
        def isolated_line(item):
            text, _, sl = item[:3]
            return (text, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop) in isolated

        pending.sort(key=lambda item: (isolated_line(item), -len(item[1])))
        predictions = self.predict([item[-1] for item in pending])
        if self.search:
            self.fits_ahead([(text, token, target, box, style, blur, sample[0])
                             for (text, token, sl, sample, height, target, box, _), (style, blur) in zip(pending, predictions)
                             if not owned[sl][sample[0]].any()])
        attempted = set()
        full_words = []
        drawn = []
        retries = []
        for (text, token, sl, sample, height, target, box, _), (style, blur) in zip(
            pending, predictions
        ):
            ink = sample[0]
            if owned[sl][ink].any():
                continue
            identity = (
                token,
                sl[1].start + box[0],
                sl[0].start + box[1],
                *box[2:],
                hashlib.sha256(
                    target[box[1] : box[1] + box[3], box[0] : box[0] + box[2]].tobytes()
                ).digest(),
            )
            if identity in attempted:
                continue
            attempted.add(identity)
            row = {
                "text": text,
                "box": [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop],
                "accepted": False,
            }
            # Do not retype part of a rejected word from a duplicate OCR crop.
            left, top = sl[1].start + box[0], sl[0].start + box[1]
            if any(
                token in word
                # A failed fit including an ellipsis must not veto the
                # complete word. Leave the dots in the original scan.
                and all(token != part.strip(".") and token != part for part in word.split())
                and left >= l - 2
                and left + box[2] <= r + 2
                and abs(top - t) < height * 0.3
                for word, l, t, r in full_words
            ):
                continue
            if (text, *row["box"]) in isolated:
                row["isolated_letters"] = True
            records.append(row)
            full_words.append((token, left, top, left + box[2]))
            if self.search:
                def validate_switch(result):
                    if row.get("isolated_letters") and result[1]["score"] < .975:
                        return "uncertain isolated letters"
                    return check_fit(*result, ref[sl], image[sl], sample, height,
                                     allowed[sl], owned[sl], True)[0]

                choices, row["search"] = self.search.select(
                    self, text, token, target, box, style, blur, ink, validate_switch,
                    skip_unbeatable=True
                )
            else:
                choices = [self.fit(token, target, box, style, blur, ink)]
            for index, result in enumerate(choices):
                if result is None:
                    row.setdefault("reason", "no fit")
                    continue
                a, info = result
                switch = len(choices) > 1 and index == 0
                strict = row.get("isolated_letters") or info.get("apostrophe_gap")
                if strict and info["score"] < .975:
                    row["reason"] = "uncertain isolated letters"
                    continue
                reason, take, metrics = check_fit(
                    a, info, ref[sl], image[sl], sample, height, allowed[sl], owned[sl], switch or strict
                )
                for better in [] if reason else self.closer(result, target, box, blur, ink):
                    second = check_fit(*better, ref[sl], image[sl], sample, height, allowed[sl], owned[sl],
                                       switch or strict)
                    if not second[0]:
                        (a, info), (reason, take, metrics) = better, second
                        break
                if reason and switch:
                    row["search"].update(decision="fallback", rejected=reason)
                    continue
                # If we skipped the inventory search for an unbeatable baseline, populate candidates
                # only when a later check (emphasis recovery or outline_retry on rejection) needs them.
                need_candidates = self.search and row.get("search", {}).get("skipped_unbeatable") and (
                    reason or (metrics["weight"] < .95 and text.isupper() and info["family"] == self.fonts.family)
                )
                if need_candidates:
                    _, row["search"] = self.search.select(
                        self, text, token, target, box, style, blur, ink, validate_switch,
                        skip_unbeatable=False, base=result
                    )
                # A thin baseline can hide real emphasis even with high cosine similarity.
                if (self.search and not reason and metrics["weight"] < .95
                        and text.isupper() and info["family"] == self.fonts.family):
                    from dialogue_type import recover_emphasis
                    better = recover_emphasis(self, text, ref[sl], image[sl], sample, height,
                                              allowed[sl], owned[sl], info, metrics, row["search"])
                    if better:
                        a, info, take, metrics = better
                        row["search"]["decision"] = "emphasis"
                row.update(info)
                if reason:
                    row["reason"] = reason
                    break
                drawn.append((row, sl, take, image[sl][take]))
                image[sl][take] = 255 - a[take]
                owned[sl] |= take
                row.pop("reason", None)
                row.update(accepted=True, metrics=metrics)
                break
            if self.search and not row.get("accepted") and row.get("search", {}).get("skipped_unbeatable"):
                _, row["search"] = self.search.select(
                    self, text, token, target, box, style, blur, ink, validate_switch,
                    skip_unbeatable=False, base=choices[0] if choices else None
                )
            key = (text, *row["box"])
            if row.get("reason") == "component" and key in screened:
                retries.append((row, token, sl, sample, height, screened[key]))
        self.forget_fits()
        if self.search:
            for row, sl, take, before in odd_fonts(self, lines, drawn):
                image[sl][take] = before
                owned[sl] &= ~take
                row.update(accepted=False, reason="font differs from its balloon", rejected_family=row["family"])
                for key in ("family", "face", "score", "metrics"):
                    row.pop(key, None)
        # Do not claim pixels until all ordinary fits have had priority.
        for row, token, sl, sample, height, poly in retries:
            self._retry_screened(row, token, ref[sl], image[sl], sample, height,
                                 poly, allowed[sl], owned[sl])
        if self.search:
            from dialogue_type import recover_blocks
            recover_blocks(self, ref, image, lines, records, allowed, owned)
            from word_recovery import recover
            recover(self, ref, image, lines, records, allowed, owned)
            import cluster_type
            cluster_type.recover(self, ref, image, lines, records, allowed, owned)
            if contours is not None:
                import outline_retry
                outline_retry.recover(self, ref, image, lines, records, allowed, owned)
                import type_clusters
                type_clusters.recover(self, ref, image, lines, records, allowed, owned)
                outline_retry.finish_marks(self, ref, image, lines, records, allowed, owned)
                import block_type
                block_type.recover(self, ref, image, lines, records, allowed, owned)
                block_type.finish_marks(self, ref, image, lines, records, allowed, owned)
                block_type.even_weight(self, ref, image, lines, records, allowed, owned)
                block_type.one_weight(self, ref, image, lines, records, allowed, owned)
                import neighbour_type
                neighbour_type.apply(self, ref, image, lines, records, allowed, owned,
                                     [line for line in original if (line[0], *line[1]) in blocked])
        balance_scan_edges(ref, image, records, pending, allowed, owned)
        if self.search:
            from dialogue_type import restore_overlaps
            restore_overlaps(ref, image, lines, records, allowed, owned)
            import tilted_type
            tilted_type.apply(self, ref, image, lines, records, allowed, owned)
        if contours is not None and self.search:
            import scan_contours
            contours.extend(scan_contours.recover(ref, image, lines, records, allowed, owned))
            type_clusters.finish_edges(ref, image, lines, records, allowed, owned)
        self.owned = owned  # What the type covers, for repairs beside it.
        # The passes above only know the lines they were given.
        records.extend(reserved_records)
        for row in records:
            if row["accepted"]:
                if self.search and contours is not None:
                    row["unconfirmed_characters"] = outline_retry.unconfirmed_characters(row)
                row["digest"] = line_digest(image, row)
                if verdicts:
                    row["second_reader"] = verdicts.get((row["text"], *row["box"]), ("unread",))[0]
        records.extend(dialogue_rejects)
        records.extend(dict(text=k[0], box=list(k[1:]), accepted=False, reason="disputed reading",
                            second_read=read) for k, read in disputed)
        return records

    def _retry_screened(self, row, token, guide, image, original, height, poly, allowed, owned):
        """Refit the capitals alone, keeping the original mask for independent QA."""
        import visual_qa as qa

        if owned[original[0]].any():
            return
        text = row["text"]
        clean = screened_letters(guide, poly, height, text, original)
        if clean is None or (clean[0] & ~original[0]).any():
            return
        ink = clean[0]
        extra = original[0] & ~ink
        stats = cv2.connectedComponentsWithStats(extra.astype("uint8"))[2][1:]
        if (not len(stats) or stats[:, 2:4].max() > .30*height
                or stats[:, 4].max() > .05*height**2):
            return
        target = np.where(qa.grow(ink, 2), 255-guide, 0).astype("uint8")
        box = cv2.boundingRect(ink.view("uint8"))
        x, y, w, h = box
        style, blur = self.predict([strip(target[y:y+h, x:x+w])])[0]
        editable = allowed & ~extra

        def evaluate(result):
            if result[1]["score"] < .975:
                return "uncertain isolated letters", None, None
            return check_fit(*result, guide, image, clean, height, editable,
                             owned, True, original=original)

        choices, search = self.search.select(
            self, text, token, target, box, style, blur, ink,
            lambda result: evaluate(result)[0])
        for index, result in enumerate(choices):
            if result is None:
                continue
            reason, take, metrics = evaluate(result)
            if reason:
                if len(choices) > 1 and index == 0:
                    search.update(decision="fallback", rejected=reason)
                continue
            a, info = result
            image[take] = 255-a[take]
            owned[take | extra] = True
            row.pop("reason")
            row.update(info)
            row.update(accepted=True, metrics=metrics, search=search,
                       isolated_letters=True, preserved_fragments=len(stats))
            return


# A font foreign to the series which only half fits is a near miss of the right one.
FOREIGN_SCORE = 0.97


def odd_fonts(engine, lines, drawn):
    """Lines set in a font which is foreign to the series and to most of their balloon.

    Asides have fonts of their own, but then all their lines do.
    """
    from block_type import blocks

    named = getattr(engine.search, "dialogue", ())
    if not named:  # Nobody has said yet which families this series uses.
        return []
    usual = {engine.fonts.family, *named}

    def letters(text):
        return sum(c.isalpha() for c in text)

    odd = []
    for group in blocks(lines, lambda r: False):
        spots = {(r["text"], *r["box"]) for r in group}
        size = sum(letters(r["text"]) for r in group)
        mine = [d for d in drawn if (d[0]["text"], *d[0]["box"]) in spots and d[0]["family"] not in usual]
        for family in {d[0]["family"] for d in mine}:
            same = [d for d in mine if d[0]["family"] == family]
            minority = len(group) >= 3 and 2 * sum(letters(d[0]["text"]) for d in same) < size
            if minority or max(d[0]["score"] for d in same) < FOREIGN_SCORE:
                odd += [d for d in same if not any(d[0] is o[0] for o in odd)]
    return odd


def screened_letters(guide, poly, height, text, original):
    """Keep a terminal period only with an unambiguous, white-rimmed baseline dot."""
    import visual_qa as qa

    letters = isolated_letters(guide, poly, height, text.removesuffix("."))
    if letters is None:
        return None
    ink, labels, ids, area = letters
    x, _, w, _ = cv2.boundingRect(ink.view("uint8"))
    right = x + w
    # Inspect even components outside the OCR polygon. A second mark can
    # indicate an ellipsis that the transcription clipped to one period.
    _, _, stats, _ = cv2.connectedComponentsWithStats((guide < 128).astype("uint8"))
    baseline = np.median(stats[ids, 1] + stats[ids, 3])
    left, top, width, high, size = stats.T
    nearby = ((left >= right) & (left-right <= .7*height)
              & (abs(top+high-baseline) <= .18*height) & (size >= 3))
    dots = np.flatnonzero(nearby)
    if not text.endswith("."):
        # A cropped speck outside the original mask cannot be mistaken
        # for a discarded period. The neighbour check still protects it.
        return None if np.isin(dots, original[2]).any() else letters
    if len(dots) != 1:
        return None
    j = dots[0]
    a, b, dw, dh, pixels = stats[j]
    if (j not in original[2] or a-right > .32*height
            or abs(b+dh-baseline) > .10*height
            or not .10*height <= min(dw, dh) <= max(dw, dh) <= .28*height
            or min(dw, dh) < .65*max(dw, dh) or pixels < .55*dw*dh
            or a+dw+2 > guide.shape[1] or b+dh+2 > len(guide)):
        return None
    dot = labels == j
    border = qa.grow(dot, 3) & ~qa.grow(dot, 1) & (labels == 0)
    if border.sum() < 12 or (guide[border] > 210).mean() < .85 or guide[dot].min() > 65:
        return None
    return ink | dot, labels, np.append(ids, j), area


def separate_apostrophe(ink, text):
    """Require a small raised mark in the transcript's punctuation slot."""
    chars = text.replace(" ", "")
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    if n != len(chars) + 1:
        return False
    boxes = stats[1:][np.argsort(stats[1:, 0])]
    letters = boxes[[c.isalpha() for c in chars]]
    _, top, _, h, _ = boxes[chars.index("'")]
    return h <= .55 * np.median(letters[:, 3]) and top + h < np.median(
        letters[:, 1] + .6 * letters[:, 3]
    )


def isolated_letters(ref, poly, height, text):
    """Separate white-outlined capitals from small flecks in textured artwork."""
    import visual_qa as qa

    chars = text.strip().replace("’", "'").replace(" ", "")
    if not re.fullmatch("[A-Z'-]{4,}", chars) or height < 16:
        return None
    line = np.zeros_like(ref)
    cv2.fillConvexPoly(line, poly, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref < 128).astype("uint8"))
    x, y, w, h, area = stats.T
    inside = np.bincount(labels[line > 0], minlength=n)
    ok = (inside >= .85 * area) & (x > 0) & (y > 0)
    ok &= (x+w < ref.shape[1]) & (y+h < len(ref))
    ok &= (area >= max(5, .008 * height**2)) & (np.maximum(w,h) <= 1.4 * height)
    ok[0] = False
    ids = np.flatnonzero(ok)
    if not len(chars) <= len(ids) <= 3 * len(chars):
        return None
    for i in ids:
        sl = np.s_[max(0, y[i]-3):y[i]+h[i]+3, max(0, x[i]-3):x[i]+w[i]+3]
        mask = labels[sl] == i
        rim = qa.grow(mask, 1)
        border = qa.grow(mask, 3) & ~rim & (labels[sl] == 0)
        if border.sum() < 12 or (ref[sl][border] > 210).mean() < .80:
            ok[i] = False
    tall = ok & (h >= .56 * height)
    if not tall.any():
        return None
    mid = np.median(y[tall] + .5*h[tall])
    ok &= tall | ((y + .5*h <= mid + .12 * height) & (h <= .55 * height))
    ids = np.flatnonzero(ok)
    if len(ids) != len(chars):
        return None
    ids = ids[np.argsort(x[ids])]
    capitals = []
    for i, ch in zip(ids, chars):
        if ch.isalpha():
            if not .56 * height <= h[i] <= 1.28 * height:
                return None
            capitals.append(i)
        elif h[i] > .55 * height:
            return None
    if len(capitals) < 4 or np.ptp(y[capitals] + .5 * h[capitals]) > .25 * height:
        return None
    ink = ok[labels]
    if "'" in chars and (chars.count("'") != 1 or not separate_apostrophe(ink, chars)):
        return None
    rim = qa.grow(ink, 1) & (labels == 0)
    if not rim.any() or (ref[rim] > 155).mean() < .72:
        return None
    return ink, labels, ids, area


def check_fit(a, info, g, o, sample, height, allowed, owned, switch, *, original=None, word_edges=False):
    """Validate without mutating pixels so a failed switch can try the original face."""
    import visual_qa as qa

    if info["score"] < .94:
        return "similarity", None, None
    ink, draw = sample[0], a > 127
    if not (covered(ink, draw) and covered(draw, ink)):
        return "component", None, None
    if not faithful(ink, draw):
        from word_recovery import soft_edges
        if not word_edges or not soft_edges(ink, draw, g, a):
            return "stroke mismatch", None, None
    take = qa.grow(ink | draw, 1) | (a > 0)
    if not allowed[take].all() or owned[take].any():
        return "protected", None, None
    if np.any(take & ~ink & (g < 128)) or np.any(take & ~qa.grow(ink, 1) & (o < 128)):
        return "neighbor", None, None
    candidate = o.copy()
    candidate[take] = 255 - a[take]
    errors, metrics = qa.lettering(g, candidate, sample, height)
    if errors:
        return ",".join(errors), None, None
    low, high = (.90, 1.10) if switch else (.86, 1.16)
    if not low <= metrics["weight"] <= high:
        return "weight", None, None
    if original is not None:
        errors, original_metrics = qa.lettering(g, candidate, original, height)
        if errors or not low <= original_metrics["weight"] <= high:
            return "original mask", None, None
        metrics["original_mask"] = original_metrics
    return None, take, metrics


def edge_curve(strength):
    """Keep every pixel on its original side of the 50% ink boundary."""
    levels = np.linspace(-1, 1, 256)
    return np.rint(127.5 * (1 + np.tanh(strength * levels) / np.tanh(strength))).astype("uint8")


def scan_captions(ref, image, lines, allowed, records):
    """Improve soft mixed-case narration without interpreting the transcription."""
    import visual_qa as qa

    captions = [(box, poly, height) for text, box, poly, height in lines
                if 14 <= height <= 68 and sum(c.islower() for c in text) >= 3
                and box[2] - box[0] >= box[3] - box[1]]
    if len(captions) < 2:
        return []
    available = allowed.copy()
    for row in records:
        if row["accepted"] or "scan_edges" in row:
            x, y, u, v = row["box"]
            available[y:v, x:u] = False
    curve = edge_curve(1.65)
    changes = []
    for box, poly, height in captions:
        x, y, u, v = box
        # Require a neighbouring caption row, excluding duplicate OCR boxes.
        if not any(min(u, c) > max(x, a) and .8 * height < abs(y-b) < 2.5 * height
                   and .65 * height <= h <= 1.5 * height
                   for (a, b, c, d), _, h in captions):
            continue
        sl = np.s_[y:v, x:u]
        g, o = ref[sl], image[sl]
        polygon = np.zeros_like(g)
        cv2.fillConvexPoly(polygon, poly, 1)
        n, ids, stats, _ = cv2.connectedComponentsWithStats((g < 128).astype("uint8"))
        inside = np.bincount(ids[polygon > 0], minlength=n)
        a, b, w, h, area = stats.T
        ok = (inside > .72 * area) & (a > 1) & (b > 1) & (a+w < u-x-1) & (b+h < v-y-1)
        ok &= (w < 1.1 * height) & (h < 1.45 * height) & (area > 4)
        ok[0] = False
        if (ok & (h > .37 * height)).sum() < 3:
            continue
        ink = ok[ids]
        rim = qa.grow(ink, 2) & ~ink
        if (g[rim] > 155).mean() < .76 or (o[rim] > 155).mean() < .75:
            continue
        take = qa.grow(ink, 1) | (rim & (g > 168) & (o > 155))
        if not available[sl][take].all() or (o[ink] < 145).mean() < .9:
            continue
        if (o[ink] < 60).mean() < .18 or (o[ink] > 48).mean() < .27:
            continue
        candidate = o.copy()
        candidate[take] = curve[o[take]]
        sample = ink, ids, np.flatnonzero(ok), area
        errors, metrics = qa.lettering(g, candidate, sample, height)
        if errors or not .88 <= metrics["weight"] <= 1.12:
            continue
        o[take] = candidate[take]
        available[sl][take] = False
        changes.append(dict(box=box, metrics=metrics))
    return changes


def balance_scan_edges(ref, image, records, pending, allowed, owned):
    """Match soft scan edges in mixed balloons without drawing new letter shapes."""
    import visual_qa as qa

    anchors = [r["box"] for r in records if r["accepted"]]
    if not anchors:
        return
    # A symmetric monotone curve keeps every pixel on its original
    # side of 50% coverage. No spatial filter can bridge a gap here.
    curve = edge_curve(1.85)
    samples = {(text, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop): (sample, height)
               for text, _, sl, sample, height, *_ in pending}
    for row in records:
        if row["accepted"] or row.get("isolated_letters") or row["reason"] in ("protected", "neighbor"):
            continue
        x, y, u, v = row["box"]
        sample, height = samples[row["text"], x, y, u, v]
        if not any(min(u, c) - max(x, a) > .4 * min(u-x, c-a)
                   and .65 * (v-y) <= d-b <= 1.5 * (v-y)
                   and (v-y) < abs((d+b)-(v+y)) < 6 * (v-y) for a, b, c, d in anchors):
            continue
        sl = np.s_[y:v, x:u]
        ink = sample[0]
        g, o = ref[sl], image[sl]
        take = qa.grow(ink, 2)
        if len(sample[2]) < 2 or np.any(take & (~allowed[sl] | owned[sl])):
            continue
        paper = qa.grow(ink, 4) & ~take
        if paper.sum() < 32 or (np.minimum(g, o)[paper] > 232).mean() < .96:
            continue
        # Avoid hardening already crisp edges, screened art or flat gray ink.
        if (o[ink] < 48).mean() < .25 or (o[ink] > 48).mean() < .22:
            continue
        candidate = o.copy()
        candidate[take] = curve[o[take]]
        errors, metrics = qa.lettering(g, candidate, sample, height)
        if errors or not .91 <= metrics["weight"] <= 1.12:
            continue
        o[take] = candidate[take]
        owned[sl] |= take
        row["scan_edges"] = metrics


def covered(source, target):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(source.view("uint8"))
    touched = np.bincount(labels[target], minlength=n)
    areas = stats[:, 4]
    return bool(n > 1 and np.all(touched[1:] >= 0.54 * areas[1:]))


def faithful(ink, draw):
    """Reject joined letters and unsupported strokes even on long lines."""
    # A P misread as F can share most of its pixels yet lose the bowl.
    # Require the enclosed paper to survive in both directions, reusing the
    # connected-component maps computed in the first direction for the second.
    hole_cc = [None, None]
    ink_cc = [None, None]
    imgs = (ink, draw)

    def get_holes(idx):
        res = hole_cc[idx]
        if res is None:
            res = native.cc_stats_u8(imgs[idx], 1, invert=True, connectivity=4)
            hole_cc[idx] = res
        return res

    def get_ink(idx):
        res = ink_cc[idx]
        if res is None:
            res = native.cc_stats_u8(imgs[idx], 1, connectivity=8)
            ink_cc[idx] = res
        return res

    k3 = np.ones((3, 3), "uint8")
    for s_idx, t_idx in ((0, 1), (1, 0)):
        source, target = imgs[s_idx], imgs[t_idx]
        n, holes, stats = get_holes(s_idx)
        x, y, w, h, area = stats.T
        interior = (
            (x > 0)
            & (y > 0)
            & (x + w < source.shape[1])
            & (y + h < len(source))
            & (area >= 5)
        )
        interior[0] = False
        if interior.any():
            _, other_holes, _ = get_holes(t_idx)
            outside = np.unique(
                np.concatenate(
                    (other_holes[0], other_holes[-1], other_holes[:, 0], other_holes[:, -1])
                )
            )
            enclosed = (other_holes != 0) & ~np.isin(other_holes, outside)
            overlap = native.label_counts_u8(holes, enclosed, n)
            if np.any(overlap[interior] < area[interior] * 0.35):
                return False
        n, labels, stats = get_ink(s_idx)
        unsupported = source & (cv2.dilate(target.astype("uint8"), k3) == 0)
        # Adjacent letters may touch in the scan. A whole missing E crossbar
        # can then hide inside the area budget of the combined component.
        # Check contiguous unsupported strokes separately in both directions.
        if unsupported.any():
            fragments = native.cc_stats_u8(unsupported, 1, connectivity=8)[2][1:]
            if np.any(fragments[:, 4] >= max(4, .25 * stats[1:, 3].max())):
                return False
        far = native.label_counts_u8(labels, unsupported, n)
        if np.any(far[1:] > np.maximum(1, 0.065 * stats[1:, 4])):
            return False
        if s_idx == 1:
            _, other, _ = get_ink(0)
            pairs, counts = np.unique(
                np.stack([labels[source & target], other[source & target]]),
                axis=1,
                return_counts=True,
            )
            if np.any(np.bincount(pairs[0, counts >= 3]) > 1):
                return False
    return True


def line_digest(image, row):
    x, y, u, v = row["box"]
    return hashlib.sha256(image[y:v, x:u].tobytes()).hexdigest()
