#!/usr/bin/env python3
"""Transplant English lettering from a low-res MANGA Plus scan onto the high-res Thai scan.

Usage: transplant.py EN_CHAPTER_DIR TH_CHAPTER_DIR OUT_DIR [--debug] [--sr MODEL]
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
WORK_W = 900  # width used for feature matching

# Local alignment on top of the global affine. A panel the Thai edition re-composed sits a few px
# off the affine, so every edge in it differs and the whole panel gets masked. Estimate a per-tile
# translation at English resolution (the TH-small grid) and use it for the diff and the paste.
LOCAL_TILE = 128        # tile size, TH-small px
LOCAL_STEP = 64         # ~50% overlap between tiles
LOCAL_MIN_STD = 8.0     # nearly blank Thai tile: nothing to correlate
LOCAL_MIN_RESPONSE = 0.15
LOCAL_MAX_SHIFT = 15.0  # px; a panel offset is a few px, more than this is a bad match

# Anime/manga super-resolution models for --sr. Weights are downloaded on first use.
MODEL_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mangatransplant" / "models"
MODELS = {
    # trained on black-and-white manga ~1200 px tall (the English MANGA Plus height): keeps screentone
    "mangajanai": ("4x_MangaJaNai_1200p_V1_ESRGAN_70k.pth",
                   "https://github.com/the-database/MangaJaNai/releases/download/1.0.0/MangaJaNai_V1_ModelsOnly.zip"),
    "anime6b": ("RealESRGAN_x4plus_anime_6B.pth",
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"),
    "animevideov3": ("realesr-animevideov3.pth",
                     "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"),
    "animesharp": ("4x-AnimeSharp.pth",
                   "https://huggingface.co/Kim2091/AnimeSharp/resolve/main/4x-AnimeSharp.pth"),
}


def list_pages(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)


def read(p):
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"cannot read {p}")
    return im


def model_path(name):
    """Local weight file for --sr NAME (a known model, a filename, or a path); downloads on first use."""
    p = Path(name).expanduser()
    if p.is_file():
        return p
    key = next((k for k in MODELS if k == name.lower()), None) or \
        next((k for k, (fn, _) in MODELS.items() if fn.lower() == p.name.lower()), None)
    if key is None:
        known = ", ".join(MODELS)
        raise SystemExit(f"--sr: unknown model {name!r} (known: {known}; or pass a .pth/.safetensors path)")
    filename, url = MODELS[key]
    dest = MODEL_DIR / filename
    if not dest.is_file():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {filename} to {dest} …")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if url.endswith(".zip"):  # a release that ships several models: keep only ours
            import zipfile
            with zipfile.ZipFile(tmp) as z, open(dest, "wb") as f:
                f.write(z.read(filename))
            tmp.unlink()
        else:
            tmp.rename(dest)
    return dest


class SuperRes:
    """Anime super-resolution model (spandrel, fp16 on CUDA) for the lettering pixels.

    Tiles the page so a full spread fits in a few GB of VRAM; tile borders are cropped off the
    output, which is where upscalers put their edge artifacts.
    """
    TILE = 384  # input pixels per tile
    PAD = 16    # input pixels of context kept around each tile

    def __init__(self, name):
        try:
            import spandrel
            import torch
        except ImportError as e:
            raise SystemExit(f"--sr needs spandrel and torch: pip install --user spandrel  ({e})")
        self.torch = torch
        self.path = model_path(name)
        desc = spandrel.ModelLoader().load_from_file(str(self.path))
        if desc.input_channels != 3 or desc.output_channels != 3:
            raise SystemExit(f"--sr: {self.path.name} is a {desc.input_channels}-channel model, "
                             f"this needs a 3-channel one")
        self.scale = int(desc.scale)
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else "cpu"
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.model = desc.model.eval().to(self.device, dtype=self.dtype)
        self.name = Path(self.path).stem
        # a manga model redraws screentone; anime models smooth it, so they only get flat regions
        self.screentone = "mangajanai" in self.name.lower()
        self.peak = 0
        print(f"sr: {self.name} x{self.scale} on {'cuda fp16' if self.cuda else 'cpu fp32'}")

    def _tile(self, rgb):
        t = self.torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
        t = t.to(self.device, dtype=self.dtype).div_(255)
        with self.torch.inference_mode():
            o = self.model(t).clamp_(0, 1)[0]
            return o.mul_(255).round_().to(self.torch.uint8).permute(1, 2, 0).cpu().numpy()

    def upscale(self, img):
        """Return a 3-channel image scaled by the model factor."""
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        f = self.scale
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out = np.empty((h * f, w * f, 3), np.uint8)
        torch = self.torch
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for y0 in range(0, h, self.TILE):
            for x0 in range(0, w, self.TILE):
                y1, x1 = min(y0 + self.TILE, h), min(x0 + self.TILE, w)
                py0, px0 = max(0, y0 - self.PAD), max(0, x0 - self.PAD)
                py1, px1 = min(h, y1 + self.PAD), min(w, x1 + self.PAD)
                o = self._tile(rgb[py0:py1, px0:px1])
                oy, ox = (y0 - py0) * f, (x0 - px0) * f
                out[y0 * f:y1 * f, x0 * f:x1 * f] = o[oy:oy + (y1 - y0) * f, ox:ox + (x1 - x0) * f]
        if self.cuda:
            torch.cuda.synchronize()
            self.peak = torch.cuda.max_memory_allocated()
        self.last_time = time.time() - t0
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def free(self):
        if self.cuda:
            self.torch.cuda.empty_cache()


def sr_map(W, f, shrink=1.0):
    """Map coords in a page scaled by `shrink` from the SR page, given the TH full -> EN map.

    The pixel-centre convention gives x_sr = f*x + (f-1)/2, then the resize gives
    x_page = shrink*x_sr + (shrink-1)/2, so both scale the matrix and offset the translation.
    """
    M = np.float32(W) * (f * shrink)
    M[:, 2] += (f - 1) / 2 * shrink + (shrink - 1) / 2
    return M


class Feat:
    sift = cv2.SIFT_create(nfeatures=4000)

    def __init__(self, img):
        self.img = img
        h, w = img.shape[:2]
        self.s = WORK_W / w
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=self.s, fy=self.s,
                           interpolation=cv2.INTER_AREA)
        self.kp, self.des = self.sift.detectAndCompute(small, None)
        self.pts = np.float32([k.pt for k in self.kp]) / self.s if self.kp else np.zeros((0, 2), np.float32)


_matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))


def match(en, th):
    """Return (2x3 similarity transform EN->TH, inlier count)."""
    if en.des is None or th.des is None or len(en.kp) < 10 or len(th.kp) < 10:
        return None, 0
    good = []
    for pair in _matcher.knnMatch(en.des, th.des, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 12:
        return None, 0
    src = en.pts[[m.queryIdx for m in good]]
    dst = th.pts[[m.trainIdx for m in good]]
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return None, 0
    n = int(inl.sum())
    scale = np.hypot(M[0, 0], M[1, 0])
    if not (0.3 < scale < 10):
        return None, 0
    return M, n


def pair_pages(en_feats, th_feats, min_inliers=40):
    """Map each EN page to the TH page it appears in (pages keep order; TH may merge spreads)."""
    pairs = []
    j = 0
    for i, ef in enumerate(en_feats):
        best = (None, 0, None)
        for k in range(max(0, j - 1), min(len(th_feats), j + 4)):
            M, n = match(ef, th_feats[k])
            if n > best[1]:
                best = (M, n, k)
        if best[1] >= min_inliers:
            pairs.append((i, best[2], best[0], best[1]))
            j = best[2]
        else:
            pairs.append((i, None, None, best[1]))
    return pairs


def refine(th, en, M):
    """ECC-refine the EN->TH transform at EN resolution.

    Returns (W_full, W_small, S): inverse maps TH full-res / TH small coords -> EN coords, and S = TH->small scale."""
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    S = 1.0 / scale
    a = cv2.resize(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY), None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
    b = cv2.cvtColor(en, cv2.COLOR_BGR2GRAY)
    W = cv2.invertAffineTransform(np.float32(M) * np.float32(S)).astype(np.float32)
    try:
        _, W = cv2.findTransformECC(cv2.GaussianBlur(a, (5, 5), 0).astype(np.float32),
                                    cv2.GaussianBlur(b, (5, 5), 0).astype(np.float32), W, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7), None, 5)
    except cv2.error:
        pass  # keep feature-based estimate
    Wf = W.copy()
    Wf[:, :2] *= S
    return Wf, W, S, a


def black_samples(a, en, W):
    """Thai-small grey values where the English page is solid black (for the black point)."""
    h, w = a.shape
    b = cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), W, (w, h),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    valid = cv2.warpAffine(np.full(en.shape[:2], 255, np.uint8), W, (w, h),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    ab = cv2.GaussianBlur(a, (9, 9), 0)
    bb = cv2.GaussianBlur(b, (9, 9), 0)
    sel = (bb < 10) & (ab < 80) & (cv2.erode(valid, np.ones((7, 7), np.uint8)) > 0)
    return ab[sel]


def black_point(samples, grays):
    """Chapter black point (0-60) from reference samples, else the dark histogram mode, else 0."""
    n = int(samples.size)
    if n >= 5000:
        return int(round(float(np.median(samples)))), "reference", n
    hist = np.zeros(256, np.int64)
    for g in grays:
        hist += np.bincount(g.ravel(), minlength=256)
    total = int(hist.sum())
    lo, hi = 8, 60
    peak = lo + int(np.argmax(hist[lo:hi + 1]))
    if total and hist[peak] >= 0.002 * total:
        return peak, "histogram", n
    return 0, "none", n


def levels_lut(B):
    """Linear levels fix: out = clip((v - B) * 255 / (255 - B)), identity for B = 0."""
    if B <= 0:
        return np.arange(256, dtype=np.uint8)
    return np.clip((np.arange(256) - B) * 255.0 / (255 - B), 0, 255).astype(np.uint8)


def _hann(h, w):
    return cv2.createHanningWindow((w, h), cv2.CV_32F)


def _tile_centres(n, length):
    """Uniform tile centres `(i + 0.5) * length / n` and their spacing (length / n).

    Putting the centres at pixel centres of an n-wide grid makes `cv2.resize(grid, (length, ...))`
    map grid sample i+0.5 exactly onto centre i, so the upsample needs no extra offset.
    """
    step = length / n
    return (np.arange(n, dtype=np.float64) + 0.5) * step, step


def _median3(g):
    """3x3 median filter, edge-padded (scipy is not a dependency)."""
    h, w = g.shape
    p = cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    return np.median(np.stack([p[j:j + h, i:i + w] for j in range(3) for i in range(3)]), axis=0)


def _fill_unknown(*grids):
    """Replace NaN tiles with the median of their known 8 neighbours, iterating outwards; then 0."""
    known = ~np.isnan(grids[0])
    nan = np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN neighbourhoods
        for _ in range(sum(known.shape)):
            if known.all():
                break
            got = np.zeros_like(known)
            for g in grids:
                h, w = g.shape
                p = cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=nan)
                vals = np.stack([p[j:j + h, i:i + w] for j in range(3) for i in range(3)])
                med = np.nanmedian(vals, axis=0)
                fill = ~known & ~np.isnan(med)
                g[fill] = med[fill]
                got |= fill
            known |= got
            if not got.any():
                break
    for g in grids:
        g[np.isnan(g)] = 0.0
    return grids


def local_shift_grid(a, b):
    """Per-tile translation that moves the warped English page onto the Thai page, TH-small px.

    a: Thai grayscale, b: English warped into Thai coordinates (both TH-small). Tiles are
    LOCAL_TILE px with ~50% overlap; a tile stays unknown when the Thai tile is nearly blank, its
    phase-correlation response is low, or the shift is over LOCAL_MAX_SHIFT. Unknown tiles are
    filled from their neighbours and the grid is 3x3 median-filtered afterwards.
    Returns float32 (dx, dy) grids and (used, total) tile counts.
    """
    h, w = a.shape
    nx = max(1, int(round(w / LOCAL_STEP)))
    ny = max(1, int(round(h / LOCAL_STEP)))
    cx, _ = _tile_centres(nx, w)
    cy, _ = _tile_centres(ny, h)
    ga = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.5)
    gb = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 1.5)
    dx = np.full((ny, nx), np.nan, np.float32)
    dy = np.full((ny, nx), np.nan, np.float32)
    windows = {}
    used = 0
    for j, yc in enumerate(cy):
        y0 = int(round(yc - LOCAL_TILE / 2))
        y0 = min(max(y0, 0), max(0, h - LOCAL_TILE))
        y1 = min(h, y0 + LOCAL_TILE)
        for i, xc in enumerate(cx):
            x0 = int(round(xc - LOCAL_TILE / 2))
            x0 = min(max(x0, 0), max(0, w - LOCAL_TILE))
            x1 = min(w, x0 + LOCAL_TILE)
            ta = ga[y0:y1, x0:x1]
            if ta.std() < LOCAL_MIN_STD:
                continue
            key = ta.shape
            if key not in windows:
                windows[key] = _hann(*key)
            win = windows[key]
            (sx, sy), r = cv2.phaseCorrelate(ta * win, gb[y0:y1, x0:x1] * win)
            if r < LOCAL_MIN_RESPONSE or np.hypot(sx, sy) > LOCAL_MAX_SHIFT:
                continue
            dx[j, i], dy[j, i] = sx, sy
            used += 1
    dx, dy = _fill_unknown(dx, dy)
    return _median3(dx).astype(np.float32), _median3(dy).astype(np.float32), used, ny * nx


def local_field(a, b):
    """Dense per-pixel sampling displacement for b (TH-small px), plus (used, total, max tile shift)."""
    h, w = a.shape
    dx, dy, used, total = local_shift_grid(a, b)
    fdx = cv2.resize(dx, (w, h), interpolation=cv2.INTER_CUBIC)
    fdy = cv2.resize(dy, (w, h), interpolation=cv2.INTER_CUBIC)
    return fdx, fdy, used, total, float(np.hypot(dx, dy).max())


def shift_remap(img, dx, dy, interp=cv2.INTER_LINEAR, value=0):
    """Sample `img` at (x + dx, y + dy)."""
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + dx, gy + dy, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=value)


STRAY_DIFF = 55      # sensitive diff threshold for stray-glyph pixels
STRAY_MIN_AREA = 25  # px; a Thai glyph at EN resolution is ~40 px of ink
STRAY_MAX_AREA = 4000  # px; art misalignment blobs are much bigger than a glyph
STRAY_MAX_SIDE = 60  # px; longest side of a glyph block (a panel border runs for hundreds)
STRAY_MIN_SIDE = 4   # px; shortest side (a 1-2 px band along a frame line is not a glyph)
STRAY_MAX_GAP = 45   # px; how far outside the lettering mask a stray glyph may sit
STRAY_SIGN = 0.70    # share of a block whose Thai-vs-English difference keeps one sign
STRAY_PAPER = 150    # px; the English page must be paper there: a stray glyph is Thai-only ink
STRAY_DILATE = 9     # px; padding round a stray glyph, like the seeds get
STRAY_PASSES = 2     # a row of stray glyphs extends one glyph per pass


def grow_stray(d, b, valid, keep):
    """Add small Thai-only ink blocks that sit just outside the lettering mask to `keep`.

    A Thai line longer than its English counterpart leaves its last glyphs beyond the masked
    area. They are weak in the normal diff (they sit on stipple) and too small for the OCR check,
    so catch them here: a block of the sensitive diff counts as a stray glyph when it is
    glyph-sized, within STRAY_MAX_GAP of the mask, and the English page has paper where it sits.

    That last test is what separates lettering from art. A frame line, a bubble outline or a speed
    line is on the same spot in both editions, so only its shifted edge differs; there the English
    ink is the darker side, or both sides are dark. A stray Thai glyph is ink that only the Thai
    edition has: the Thai side dark over most of the block, the English side light. Panel borders
    that do satisfy that (a Thai frame whose English counterpart is offset by a px) are then
    caught by the size limits: a glyph is 8-25 px on its longest side, a frame fragment is a 1-5 px
    band running for 50-500 px, and masking one pastes the English frame a couple of px off its
    Thai one and doubles it.
    `d` is the signed 3x3-blurred Thai-minus-English difference and `b` the blurred English page,
    both int16 in the TH-small grid. Returns components added.
    """
    m = (np.abs(d) > STRAY_DIFF).astype(np.uint8)
    m[cv2.erode(valid, np.ones((7, 7), np.uint8)) == 0] = 0
    # The 2x2 open drops one-pixel-wide stipple noise. A Thai glyph at EN resolution is 1-2 px
    # wide though, so the open also thins a real glyph (the "ว" of the Kagurabachi 139 title goes
    # from 41 px to 23 px, under STRAY_MIN_AREA): areas are measured on the un-opened mask and the
    # open only decides which blocks are noise.
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    added = 0
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STRAY_DILATE, STRAY_DILATE))
    for _ in range(STRAY_PASSES):
        dist = cv2.distanceTransform((keep == 0).astype(np.uint8), cv2.DIST_L2, 5)
        grown = np.zeros_like(keep)
        before = added
        for c in range(1, n):
            x, y, bw, bh, area = stats[c]
            if area < STRAY_MIN_AREA or area > STRAY_MAX_AREA:
                continue
            if max(bw, bh) > STRAY_MAX_SIDE or min(bw, bh) < STRAY_MIN_SIDE:
                continue
            pix = lab[y:y + bh, x:x + bw] == c
            if not np.any(opened[y:y + bh, x:x + bw][pix]):
                continue  # pure stipple noise: nothing of it survived the 2x2 open
            if not np.any(keep[y:y + bh, x:x + bw][pix] == 0):
                continue  # already masked by an earlier pass
            if float(dist[y:y + bh, x:x + bw][pix].min()) > STRAY_MAX_GAP:
                continue
            dv = d[y:y + bh, x:x + bw][pix]
            neg = int(np.count_nonzero(dv < 0))
            if neg < STRAY_SIGN * dv.size:
                continue  # Thai side not darker over most of the block: not Thai-only ink
            if float(b[y:y + bh, x:x + bw][pix].mean()) < STRAY_PAPER:
                continue  # English has ink of its own there (art), so this is not stray lettering
            grown[y:y + bh, x:x + bw][pix] = 255
            added += 1
        if added == before:
            break
        keep |= cv2.dilate(grown, ellipse)
    return added


WORD_DIFF = 40        # inside an English word box, any pixel differing this much is lettering
WORD_PAD_LONG = 1.2   # box growth along the text line, in text heights (outline, clipped ends, an
                      # ellipsis Lens leaves out of the line)
WORD_PAD_SHORT = 0.45  # box growth across the line, in text heights (outline, accents, descenders)
LATIN = re.compile("[A-Za-z]")


def word_boxes_small(boxes, W, field=None):
    """English Lens boxes (EN px, with rotation r) -> rotated rects ((cx, cy), (w, h), deg) in TH-small px.

    `W` maps TH-small to EN (it is used with WARP_INVERSE_MAP), so the boxes go through its inverse.
    The local field pulled the English page by (dx, dy) at each point, so each box moves back by it.
    """
    inv = cv2.invertAffineTransform(W)
    out = []
    for b in boxes:
        c = (b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)
        pts = cv2.boxPoints((c, (b["w"], b["h"]), float(np.degrees(b.get("r", 0)))))
        (cx, cy), (w, h), ang = cv2.minAreaRect(cv2.transform(pts[None], inv)[0])
        if field is not None:
            fdx, fdy = field[0], field[1]
            iy = int(np.clip(round(cy), 0, fdx.shape[0] - 1))
            ix = int(np.clip(round(cx), 0, fdx.shape[1] - 1))
            cx, cy = cx - float(fdx[iy, ix]), cy - float(fdy[iy, ix])
        out.append(((cx, cy), (w, h), ang))
    return out


def word_mask(diff, rects, valid):
    """Letter pixels inside each English word box.

    Lens says a word is there, so a weaker difference than the seed threshold counts. Small sound
    effects on screentone differ only a little from the Thai art, and their letters fall apart into
    pieces too small to be seeds ("GONG" came out as "GO").
    """
    out = np.zeros(diff.shape, np.uint8)
    for (cx, cy), (w, h), ang in rects:
        short = min(w, h)
        grow = (w + 2 * WORD_PAD_LONG * short, h + 2 * WORD_PAD_SHORT * short) if w >= h else \
               (w + 2 * WORD_PAD_SHORT * short, h + 2 * WORD_PAD_LONG * short)
        poly = np.zeros(diff.shape, np.uint8)
        cv2.fillPoly(poly, [cv2.boxPoints(((cx, cy), grow, ang)).astype(np.int32)], 255)
        if not poly.any():
            continue
        x, y, bw, bh = cv2.boundingRect(cv2.findNonZero(poly))
        sl = np.s_[y:y + bh, x:x + bw]
        letters = ((diff[sl] > WORD_DIFF) & (poly[sl] > 0)).astype(np.uint8) * 255
        letters = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        letters = cv2.dilate(letters, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        out[sl] |= letters & poly[sl]
    out[valid == 0] = 0
    return out


def text_mask_small(a, en, W, debug=False, local=True, stray=True, words=None, want_words=False,
                    src_rects=None, exclude=None):
    """Lettering difference mask at EN resolution, in TH-small coordinates.

    With `local`, the warped English page (and its valid mask) is first pulled into place by the
    per-tile translation field, so a locally re-composed panel matches instead of being masked.
    With `stray`, glyphs of a longer Thai line that stick out beyond the mask are added to it.
    Returns (mask, field, stray components added) where field is (dx, dy, used, total, max shift)
    in TH-small px, or None.
    """
    h, w = a.shape
    b = cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), W, (w, h),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    valid = cv2.warpAffine(np.full(en.shape[:2], 255, np.uint8), W, (w, h),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    field = None
    if local:
        fdx, fdy, used, total, mx = local_field(a, b)
        b = shift_remap(b, fdx, fdy, value=255)
        valid = shift_remap(valid, fdx, fdy, interp=cv2.INTER_NEAREST)
        field = (fdx, fdy, used, total, mx)
    da = cv2.GaussianBlur(a, (3, 3), 0).astype(np.int16)
    db = cv2.GaussianBlur(b, (3, 3), 0).astype(np.int16)
    diff = np.abs(da - db).astype(np.uint8)
    m = (diff > 90).astype(np.uint8) * 255
    m[cv2.erode(valid, np.ones((7, 7), np.uint8)) == 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    seeds = np.zeros_like(m)
    for c in range(1, n):
        x, y, bw, bh, area = stats[c]
        if area >= 120 and max(bw, bh) >= 12:
            seeds[lab == c] = 255
    wm = None
    if words:
        wm = word_mask(diff, word_boxes_small(words, W, field), valid)
        seeds |= wm
    swm = None
    if src_rects:
        # lines Lens read on the source page: their letters go even where they differ only a little
        swm = word_mask(diff, src_rects, valid)
        seeds |= swm
    # replace the whole neighbourhood of each text block, so faint Thai marks (tone marks, AA) can't survive
    keep = cv2.dilate(seeds, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    keep[valid == 0] = 0
    added = 0
    if stray:
        added = grow_stray(da - db, db, valid, keep)
        keep[valid == 0] = 0
    if exclude:
        # English-only page furniture (the end-of-chapter plate): never pasted
        inv = cv2.invertAffineTransform(W)
        for x, y, w_, h_ in exclude:
            pts = np.float32([[x, y], [x + w_, y], [x + w_, y + h_], [x, y + h_]])
            if field is not None:
                c = cv2.transform(pts[None], inv)[0].mean(0)
                iy = int(np.clip(round(c[1]), 0, field[0].shape[0] - 1))
                ix = int(np.clip(round(c[0]), 0, field[0].shape[1] - 1))
                shift = np.float32([field[0][iy, ix], field[1][iy, ix]])
            else:
                shift = np.float32([0, 0])
            poly = (cv2.transform(pts[None], inv)[0] - shift).astype(np.int32)
            for m_ in (keep, wm, swm):
                if m_ is not None:
                    cv2.fillPoly(m_, [poly], 0)
    if want_words:
        return keep, field, added, wm, swm
    return keep, field, added


SR_FLAT = 0.80  # share of near-white/near-black Lanczos pixels that means a flat background


def sr_region_choice(n, lab, gray):
    """Per mask component: is the lettering on a flat background (use the model) or on art?

    A speech bubble or caption box is near-white (or the lettering is solid black) around the text,
    so most Lanczos pixels sit at one extreme. Sound effects and captions drawn over screentone or
    stipple keep those midtones, and the anime model would smooth them into a flat blotch, so those
    regions keep the Lanczos pixels. Returns a bool per label; label 0 is the soft fringe of a
    blurred mask edge, outside every component, and keeps the model so a page whose regions all
    use it stays byte-identical to --sr without this split.
    """
    choice = np.ones(max(n, 1), bool)
    for c in range(1, n):
        choice[c] = False
        vals = gray[lab == c]
        if vals.size:
            flat = float(np.mean((vals > 225) | (vals < 40)))
            choice[c] = flat >= SR_FLAT
    return choice


def clean_lettering(patch, sharpen=True):
    """Push near-white to white and near-black to black.

    Without a super-resolution model the lettering also gets an unsharp mask, because Lanczos
    upscaling is soft. Super-resolved lettering is sharp already: sharpening it only adds halos.
    """
    lut = np.clip((np.arange(256) - 30) * 255.0 / (225 - 30), 0, 255).astype(np.uint8)
    if not sharpen:
        return cv2.LUT(patch, lut)
    blur = cv2.GaussianBlur(patch, (0, 0), 2.0)
    sharp = cv2.addWeighted(patch, 1.8, blur, -0.8, 0)
    return cv2.LUT(sharp, lut)


def warp_lettering(en, en_sr, Wf, S, size):
    """Warp the English page into TH full-res coords, from the super-resolved page when given one.

    The SR page is `f` times the EN page and the result is only ~1/S (~1.83x) bigger, so shrinking
    the SR page to the target scale with INTER_AREA first and then warping keeps more detail than
    one LANCZOS resample from 4x.
    """
    if en_sr is None:
        return cv2.warpAffine(en, Wf, size, flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                              borderValue=(255, 255, 255))
    f = en_sr.shape[1] / en.shape[1]
    shrink = 1 / (f * S)
    if abs(shrink - 1) < 0.02:  # main pre-shrinks the SR page to this scale
        page, shrink = en_sr, 1.0
    else:
        page = cv2.resize(en_sr, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(page, sr_map(Wf, f, shrink), size,
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(255, 255, 255))


HALFTONE_REGULAR = 30.0  # spectrum peak/median above this: a regular dot grid, not random stipple


def halftone_periodicity(grays, max_pages=20, T=128):
    """Median spectral peakiness of flat midtone screentone tiles on the Thai pages.

    Regular halftone (a dot grid) gives sharp spectrum peaks (Chainsaw Man ~80); random stipple
    (Kagurabachi 139 ~13) gives a flat spectrum. Returns 0 when no screentone tile is found.
    """
    win = np.outer(np.hanning(T), np.hanning(T)).astype(np.float32)
    scores = []
    for gray in grays[:max_pages]:
        g = gray.astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), 4)
        low = cv2.GaussianBlur(g, (0, 0), 6)
        for y in range(0, g.shape[0] - T, T):
            for x in range(0, g.shape[1] - T, T):
                lt = low[y:y + T, x:x + T]
                if not (70 < lt.mean() < 200 and lt.std() < 25):
                    continue
                f = np.abs(np.fft.fftshift(np.fft.fft2(hp[y:y + T, x:x + T] * win)))
                c = T // 2
                f[c - 4:c + 5, c - 4:c + 5] = 0
                scores.append(float(f.max() / (np.median(f) + 1e-6)))
    return float(np.median(scores)) if scores else 0.0


TONE_RING = 14      # full-res px: Thai band around each patch that sets its brightness
TONE_SIGMA = 18.0   # full-res px: how far the correction spreads into the patch
TONE_MAX = 60       # |Thai - English| above this in the ring is different art, not a tone shift


def tone_match(en_c, th, mask, valid, busy):
    """Shift the pasted English pixels' brightness to the Thai print around them.

    The two editions print screentone at different densities and the upscaler adds its own tone,
    so a patch over art can read as a lighter or darker square. The low-frequency difference
    (Thai minus English) is measured on a ring just outside the patch and spread into it by
    normalized convolution; dots and letters keep their own detail. Inside a bubble the ring is
    white paper on both sides, so nothing moves.
    """
    m = mask > 127
    if not m.any():
        return en_c
    ring = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TONE_RING + 1,) * 2)) > 0
    ring &= ~m & (valid > 0) & ~busy
    tg = cv2.GaussianBlur(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)
    eg = cv2.GaussianBlur(cv2.cvtColor(en_c, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)
    d = tg - eg
    ring &= np.abs(d) < TONE_MAX
    if not ring.any():
        return en_c
    ys, xs = np.nonzero(m)
    pad = int(3 * TONE_SIGMA)
    y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
    sl = np.s_[y0:y1, x0:x1]
    # the correction is a smooth field: build it at 1/4 resolution, then scale it back up
    hh, ww = y1 - y0, x1 - x0
    sm = (max(1, ww // 4), max(1, hh // 4))
    w = cv2.resize(ring[sl].astype(np.float32), sm, interpolation=cv2.INTER_AREA)
    dd = cv2.resize(d[sl] * ring[sl], sm, interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(dd, (0, 0), TONE_SIGMA / 4)
    den = cv2.GaussianBlur(w, (0, 0), TONE_SIGMA / 4)
    corr = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0)
    corr = cv2.resize(corr * np.clip(den / 0.05, 0, 1), (ww, hh), interpolation=cv2.INTER_LINEAR)
    den = None
    out = en_c.copy()
    # ink and paper (lettering, outlines, kept Japanese sound effects) stay put; only the grey
    # screentone between them carries the shift
    eg_sl = cv2.cvtColor(out[sl], cv2.COLOR_BGR2GRAY).astype(np.float32)
    mid = np.clip(1 - np.abs(eg_sl - 128) / 110, 0, 1)
    sub = out[sl].astype(np.float32) + (corr * mid)[..., None]
    out[sl] = np.where(m[sl][..., None], np.clip(sub, 0, 255), out[sl]).astype(np.uint8)
    return out


CURVE_STEP = 4        # sample every Nth pixel per axis when learning the curve
CURVE_MIN = 150       # samples an English grey level needs before its median counts


def tone_curve(th, en_c, valid, mask):
    """LUT that maps the pasted English greys to the source print, learned from shared art.

    Outside the patches both editions show the same art at the same spot, so each English grey
    level's median source value there says how the source prints it. Upscaled English lines are
    thin grey where the source has solid black, and its paper is a little grey: the curve fixes
    both, whatever the patch contains (a bubble's paper and ink map to paper and ink).
    Returns None when there is too little shared art to learn from.
    """
    near = cv2.dilate((mask > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    sel = (valid > 0) & ~near
    sel = sel[::CURVE_STEP, ::CURVE_STEP]
    t = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)[::CURVE_STEP, ::CURVE_STEP][sel]
    e = cv2.cvtColor(en_c, cv2.COLOR_BGR2GRAY)[::CURVE_STEP, ::CURVE_STEP][sel]
    if e.size < 20000:
        return None
    xs, ys = [], []
    for lo in range(0, 256, 8):
        b = (e >= lo) & (e < lo + 8)
        if b.sum() >= CURVE_MIN:
            xs.append(float(np.median(e[b])))
            ys.append(float(np.median(t[b])))
    if len(xs) < 6:
        return None
    ys = np.maximum.accumulate(np.array(ys))  # monotone: a darker English grey never prints lighter
    lut = np.interp(np.arange(256), [0.0] + xs + [255.0], [min(ys[0], 0.0)] + list(ys) + [max(ys[-1], 255.0)])
    return np.clip(lut, 0, 255).astype(np.uint8)


LA_SIGMA = float(os.environ.get("LA_SIGMA", 3.0))    # full-res px: blur before comparing, so stipple averages out
LA_DIFF = float(os.environ.get("LA_DIFF", 35))       # blurred grey difference that marks lettering (either edition's)
LA_GROW = int(os.environ.get("LA_GROW", 6))          # full-res px added round each differing pixel
LA_FEATHER = float(os.environ.get("LA_FEATHER", 6))  # full-res px over which the patch fades into the source


def english_only_ink(tg, eg):
    """Solid English ink blobs (punctuation, small letters) where the source has no solid ink.

    A blurred comparison misses an ellipsis dot on screentone, and screentone dots are too small
    to survive an opening that keeps a punctuation dot.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    e = cv2.morphologyEx((eg < SOLID_INK).astype(np.uint8), cv2.MORPH_OPEN, k)
    t = cv2.morphologyEx((tg < SOLID_INK).astype(np.uint8), cv2.MORPH_OPEN, k)
    # punctuation sits on light print; on dark stipple the upscaled English art itself is solid
    light = cv2.GaussianBlur(tg.astype(np.float32), (0, 0), 4) > 150
    return (e > 0) & ~(cv2.dilate(t, k) > 0) & light


SOLID_INK = 70  # grey below which a pixel is solid ink


def local_alpha(th, en_c, mask, valid):
    """Blend weight that replaces only where the editions differ, fading into the source print.

    The lettering mask covers whole text blocks plus a wide margin, so pasting all of it swaps
    sharp source screentone for the softer upscaled English one in a visible block. Inside the
    mask only pixels where the (blurred) editions differ, i.e. either edition's lettering, take
    the English page; the rest keeps the source, with a soft fade between the two.
    """
    m = mask > 127
    out = np.zeros(mask.shape, np.float32)
    if not m.any():
        return out
    ys, xs = np.nonzero(m)
    pad = int(3 * (LA_GROW + LA_FEATHER + LA_SIGMA))
    y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
    sl = np.s_[y0:y1, x0:x1]
    tg = cv2.GaussianBlur(cv2.cvtColor(th[sl], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), LA_SIGMA)
    eg = cv2.GaussianBlur(cv2.cvtColor(en_c[sl], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), LA_SIGMA)
    diff = ((np.abs(tg - eg) > LA_DIFF) & m[sl]).astype(np.uint8)
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    raw_t = cv2.cvtColor(th[sl], cv2.COLOR_BGR2GRAY)
    raw_e = cv2.cvtColor(en_c[sl], cv2.COLOR_BGR2GRAY)
    diff |= (english_only_ink(raw_t, raw_e) & m[sl]).astype(np.uint8)
    g = int(LA_GROW + LA_FEATHER)
    r = cv2.dilate(diff, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2))
    a = cv2.GaussianBlur(r.astype(np.float32), (0, 0), LA_FEATHER / 2)
    # never reach past the lettering mask, which itself has a soft edge
    a *= cv2.GaussianBlur(mask[sl], (0, 0), 1.5).astype(np.float32) / 255
    a[valid[sl] == 0] = 0
    out[sl] = a
    return out


SY_PATCH = int(os.environ.get("SY_PATCH", 16))     # full-res px: square copied from the source print per step
SY_STEP = int(os.environ.get("SY_STEP", 8))       # full-res px: grid step, so neighbouring squares overlap by half
SY_SEARCH = int(os.environ.get("SY_SEARCH", 120))  # full-res px: how far from a square its replacement may come
SY_GUIDE = float(os.environ.get("SY_GUIDE", 4))    # weight of matching the English page's tone vs continuing the pixels already there
SY_PLAIN = float(os.environ.get("SY_PLAIN", 14))  # grey std below which the English page is plain paper/black
SY_CHECK = float(os.environ.get("SY_CHECK", 2.5)) # full-res px blur when checking a rebuilt area against the English art
SY_FALLBACK = float(os.environ.get("SY_FALLBACK", 18))  # mean blurred grey gap above which the English page is used
SY_FAKE = float(os.environ.get("SY_FAKE", 7.5))  # false strokes (blurred gradient over the English page's, beyond
#                                                 # what the print round the hole shows) above which too
SY_PAPER = float(os.environ.get("SY_PAPER", 0.7))  # source paper share round a hole above which it sits on paper
SY_FLAT = float(os.environ.get("SY_FLAT", 0.25))  # share of grey pixels below which an English area is flat
SY_TEX = float(os.environ.get("SY_TEX", 0.35))  # share of grey pixels round a pixel that means screentone
SY_DIFF = float(os.environ.get("SY_DIFF", 30))  # blurred difference left in the mask that is source lettering
SY_INK = float(os.environ.get("SY_INK", 40))  # blurred grey gap that makes a pixel one edition's ink
SY_OUTLINE = int(os.environ.get("SY_OUTLINE", 2))  # full-res px of outline kept round English letters
SY_GROW = int(os.environ.get("SY_GROW", 6))  # full-res px: hole reaches this far past differing source pixels
SY_SIGMA = float(os.environ.get("SY_SIGMA", 2.0))    # full-res px: blur that turns dots into tone for the English guide


SY_LOCK = os.environ.get("SY_LOCK", "1") == "1"  # lattice-locked rebuild of regular dot screens
SY_LOCK_TOL = float(os.environ.get("SY_LOCK_TOL", 0.3))  # px a donor offset may miss a lattice vector by
SY_LOCK_GUARD = float(os.environ.get("SY_LOCK_GUARD", 30))  # blurred grey gap to the English art where the
#                                                           # locked fill gives way to the plain rebuild
SL_R = 24  # px: longest screen period looked for
# guided inpainting network (ginp.py) that fills holes from the English page's shapes and the print
# round the hole; "" turns it off. It ranks above the dot-grid lock and the patch rebuild on the
# held-out benchmark, so it fills first and they only get the holes it fails the checks on
SY_MODEL = os.environ.get("SY_MODEL", str(Path(__file__).resolve().parent / "models" / "ginp.pt"))
SY_MODEL_KEEP = os.environ.get("SY_MODEL_KEEP", "1") == "1"  # the model also takes line art / solid areas
SY_MODEL_TILE = int(os.environ.get("SY_MODEL_TILE", 512))  # px: largest core one model call fills
SY_MODEL_TONE = float(os.environ.get("SY_MODEL_TONE", 3))  # full-res px blur of the model's tone correction
SY_MODEL_PAD = int(os.environ.get("SY_MODEL_PAD", 96))  # full-res px of print round a hole the model sees


def _masked_acorr(x, m):
    """Masked normalised autocorrelation of x over mask m, centred (offset (0, 0) in the middle)."""
    H, W = x.shape
    sh = (2 * H, 2 * W)
    xm = (x - x[m].mean()) * m
    Fx, Fm = np.fft.rfft2(xm, sh), np.fft.rfft2(m.astype(np.float64), sh)
    num = np.fft.irfft2(Fx * np.conj(Fx), sh)
    den = np.fft.irfft2(Fm * np.conj(Fm), sh)
    var = (xm ** 2).sum() / max(m.sum(), 1)
    c = num / np.maximum(den, 1) / max(var, 1e-6)
    c[den < 0.12 * m.sum()] = -1  # too few overlapping pairs
    return np.fft.fftshift(c)


def screen_lattice(x, m, N=512, sharp=12.0, min_corr=0.5, max_period=12.0):
    """(a, b): sub-pixel lattice vectors (dy, dx) of a regular dot screen in x over mask m, or
    None. The two strongest non-collinear spectral peaks are the reciprocal basis and the lattice
    its inverse, reduced to the shortest basis; the masked autocorrelation must confirm it at a, b,
    a+b and a-b (stipple and hatching do not)."""
    if m.sum() < 300:
        return None
    x = x.astype(np.float64)
    xm = (x - x[m].mean()) * m
    w = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(xm * w, (N, N))))
    f = (np.arange(N) - N // 2) / N
    fy, fx = np.meshgrid(f, f, indexing='ij')
    fr = np.hypot(fy, fx)
    band = (fr > 1 / SL_R) & (fr < 0.5)
    F[~band] = 0
    floor = np.median(F[band])
    F = F * (fy > 0) + F * ((fy == 0) & (fx > 0))  # half plane: each peak once
    pk = []
    for _ in range(6):
        i = np.unravel_index(np.argmax(F), F.shape)
        if F[i] < sharp * floor:
            break
        pk.append(np.array([fy[i], fx[i]]))
        F[max(0, i[0] - 6):i[0] + 7, max(0, i[1] - 6):i[1] + 7] = 0
    if len(pk) < 2:
        return None
    f1, f2 = pk[0], None
    for v in pk[1:]:
        if abs(f1 @ v) / (np.hypot(*f1) * np.hypot(*v)) < 0.85:
            f2 = v
            break
    if f2 is None:
        return None
    L = np.linalg.inv(np.array([f1, f2]))
    a, b = L[:, 0], L[:, 1]
    for _ in range(8):
        n_ = lambda v: np.hypot(*v)
        if n_(a + b) < max(n_(a), n_(b)):
            a, b = (a + b, b) if n_(a) > n_(b) else (a, a + b)
        elif n_(a - b) < max(n_(a), n_(b)):
            a, b = (a - b, b) if n_(a) > n_(b) else (a, a - b)
        else:
            break
    if max(np.hypot(*a), np.hypot(*b)) > max_period:
        return None
    c = _masked_acorr(x, m)
    ctr = np.array(c.shape) // 2

    def at(v):
        y, xx = ctr[0] + v[0], ctr[1] + v[1]
        y0, x0 = int(np.floor(y)), int(np.floor(xx))
        if not (0 <= y0 < c.shape[0] - 1 and 0 <= x0 < c.shape[1] - 1):
            return -1
        fy_, fx_ = y - y0, xx - x0
        return ((1 - fy_) * (1 - fx_) * c[y0, x0] + (1 - fy_) * fx_ * c[y0, x0 + 1]
                + fy_ * (1 - fx_) * c[y0 + 1, x0] + fy_ * fx_ * c[y0 + 1, x0 + 1])
    if min(at(v) for v in (a, b, a + b, a - b)) < min_corr:
        return None
    return a, b


def lattice_offsets(a, b, R, tol):
    """ok[dy + R, dx + R]: the offset (dy, dx) lies within tol px of a lattice vector i*a + j*b."""
    Minv = np.linalg.inv(np.stack([a, b], 1))
    dy, dx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float64)
    u = np.round(Minv[0, 0] * dy + Minv[0, 1] * dx)
    v = np.round(Minv[1, 0] * dy + Minv[1, 1] * dx)
    ok = np.hypot(dy - (u * a[0] + v * b[0]), dx - (u * a[1] + v * b[1])) <= tol
    ok[R, R] = False
    return ok


def fill_patches(th, tg, eg, hole, forbid, lat=None, allow=None):
    """Fill `hole` of the source page th (BGR; tg its grey as float) square by square with the
    nearby source square that best continues the pixels already there and whose blurred tone best
    matches the English page eg (grey float) at that spot. Squares touching `forbid` or the hole
    are never copied. With `lat` = (a, b), a screen's lattice vectors, a donor square must sit
    within SY_LOCK_TOL px of a lattice vector from the square it fills, so every copied dot lands
    in phase; with `allow`, donors come only from those pixels. Returns (filled image, mask of
    the hole pixels actually filled)."""
    H, W = hole.shape
    out = th.copy()
    tl = cv2.GaussianBlur(tg, (0, 0), SY_SIGMA)
    gl = cv2.GaussianBlur(eg, (0, 0), SY_SIGMA)
    bad = forbid | hole
    if allow is not None:
        bad = bad | ~allow
    bad = bad.astype(np.float32)
    om = lattice_offsets(np.asarray(lat[0]), np.asarray(lat[1]), SY_SEARCH + SY_PATCH, SY_LOCK_TOL) \
        if lat is not None else None
    known = ~hole
    tk = cv2.GaussianBlur(tg, (0, 0), 1.0)  # continuity on lightly blurred pixels: lines, not single dots
    cur = tk.copy()
    P, B, R = SY_PATCH, SY_STEP, SY_SEARCH
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8))
    for c in range(1, n):
        x, y, w, h, _ = stats[c]
        for by in range(max(0, y - B), min(H - P, y + h) + 1, B):
            for bx in range(max(0, x - B), min(W - P, x + w) + 1, B):
                win = np.s_[by:by + P, bx:bx + P]
                todo = hole[win] & ~known[win]
                if not todo.any():
                    continue
                sy0, sy1 = max(0, by - R), min(H, by + P + R)
                sx0, sx1 = max(0, bx - R), min(W, bx + P + R)
                kn = known[win].astype(np.float32)
                ho = hole[win].astype(np.float32)
                cost = np.zeros((sy1 - sy0 - P + 1, sx1 - sx0 - P + 1), np.float32)
                if kn.sum() >= 8:
                    cost += cv2.matchTemplate(tk[sy0:sy1, sx0:sx1], cur[win], cv2.TM_SQDIFF, mask=kn) / kn.sum()
                cost += SY_GUIDE * cv2.matchTemplate(tl[sy0:sy1, sx0:sx1], gl[win], cv2.TM_SQDIFF, mask=ho) / max(ho.sum(), 1)
                # candidates touching any lettering or hole are not clean source print
                bsum = cv2.boxFilter(bad[sy0:sy1, sx0:sx1], -1, (P, P), normalize=False, anchor=(0, 0))
                cost[bsum[:cost.shape[0], :cost.shape[1]] > 0] = np.inf
                if om is not None:
                    # candidate (cy, cx) sits at offset (sy0 + cy - by, sx0 + cx - bx) from the square
                    oy0, ox0 = sy0 - by + R + P, sx0 - bx + R + P
                    cost[~om[oy0:oy0 + cost.shape[0], ox0:ox0 + cost.shape[1]]] = np.inf
                if not np.isfinite(cost).any():
                    continue
                cy, cx = np.unravel_index(int(np.argmin(cost)), cost.shape)
                src = np.s_[sy0 + cy:sy0 + cy + P, sx0 + cx:sx0 + cx + P]
                out[win][todo] = th[src][todo]
                cur[win][todo] = tk[src][todo]
                known[win] |= todo
    return out, known & hole


def lock_screens(th, tg, eg, hole, forbid, plain, ink=None, pad=200):
    """Rebuild holes in regular dot screens with the lattice-locked fill (donors in phase, from the
    hole's own tone region), keeping the plain rebuild `plain` wherever the locked result departs
    from the English art (other art crossing the hole: a sleeve edge, a fold). `ink`: where the
    source has lettering (its own ink and anything under English letters); the rest of the area
    the English paste covers is still clean print here, since donors must also sit in the hole's
    screen region and on its lattice (a bubble's dots between letters). Returns the image."""
    H, W = hole.shape
    out = plain.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(hole.astype(np.uint8), np.ones((25, 25), np.uint8)))
    for c in range(1, n):
        x, y, w, h, _ = st[c]
        y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
        sl = np.s_[y0:y1, x0:x1]
        hc = hole[sl] & (lab[sl] == c)
        if hc.sum() < 30:
            continue
        clean = ~((forbid[sl] if ink is None else ink[sl]) | hole[sl])
        # the hole's tone region: source tone (3 px blur, unclean pixels ignored) within 25 grey
        # levels of the tone just round the hole, connected to it (a bubble's screen, not the speed
        # lines past its outline)
        vis = clean.astype(np.float32)
        sb = cv2.GaussianBlur(tg[sl] * vis, (0, 0), 3) / np.maximum(cv2.GaussianBlur(vis, (0, 0), 3), 1e-3)
        r0 = (cv2.dilate(hc.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & clean
        if r0.sum() < 20:
            continue
        near = (np.abs(sb - np.median(sb[r0])) < 25) | hc
        nl, cl = cv2.connectedComponents(near.astype(np.uint8))
        allow = np.isin(cl, np.unique(cl[hc & (cl > 0)])) & clean
        # the screen's lattice, read from that region near the hole
        ring = (cv2.dilate(hc.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0) & allow
        lat = screen_lattice(tg[sl], ring)
        if os.environ.get("MT_LOCKDBG"):
            print(f"lock: hole at {x},{y} {w}x{h} px {int(hc.sum())} ring {int(ring.sum())} lattice {lat}", flush=True)
        if lat is None:
            continue
        lk, fl = fill_patches(th[sl], tg[sl], eg[sl], hc, ~clean & ~hc, lat, allow)
        # where the locked fill's 2.5 px blur departs from the English art (after the overall tone
        # offset), the region limit kept out art the hole crosses: the plain rebuild stays there
        lb = cv2.GaussianBlur(cv2.cvtColor(lk, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2.5)
        d = lb - cv2.GaussianBlur(eg[sl], (0, 0), 2.5)
        d = np.abs(d - np.median(d[hc]))
        keep = (cv2.dilate((d > SY_LOCK_GUARD).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) | ~fl
        use = hc & ~keep
        out[sl][use] = lk[use]
    return out


DN_SHARP = float(os.environ.get("DN_SHARP", 0.9))  # donor fine detail vs the source's, below which it is too soft
DN_CORR = float(os.environ.get("DN_CORR", 0.85))   # donor/source fine-detail correlation: the same print
DN_TOL = float(os.environ.get("DN_TOL", 22))       # 2 px blurred grey gap to the English art a donor may show
DN_CONS = float(os.environ.get("DN_CONS", 70))     # ... and when two other editions agree with it (the English odd one out)
DN_SHARP_EDS_MIN = int(os.environ.get("DN_SHARP_EDS_MIN", 3))  # sharp editions above which soft ones are not aligned as voters


class Donors:
    """Other-language editions of the source chapter: same master art, other lettering.

    for_page(src_grey, k) finds each edition's page showing the source page (SIFT, homography,
    then ECC on a 2 px blur) and returns [(donor grey warped onto the source, valid mask)].
    """

    def __init__(self, dirs):
        self.sift = cv2.SIFT_create(4000)
        self.eds = [list_pages(d) for d in dirs]
        self.feat = {}
        self.sharp = [[] for _ in dirs]  # measured sharpness per edition: soft ones are dropped early

    def _feat(self, p):
        if p not in self.feat:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            self.feat[p] = self.sift.detectAndCompute(small, None)
        return self.feat[p]

    def for_page(self, src_g, k):
        H, W = src_g.shape
        ks, ds = self.sift.detectAndCompute(cv2.resize(src_g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), None)
        if ds is None:
            return []

        def one(e):
            pages, sh = self.eds[e], self.sharp[e]
            sharp_eds = sum(len(x) >= 2 and max(x) >= DN_SHARP - 0.03 for x in self.sharp)
            if len(sh) >= 2 and max(sh) < DN_SHARP - 0.03 and sharp_eds >= DN_SHARP_EDS_MIN:
                # a softer print than the source is only a voter (see donor_usable); with three
                # sharp editions those vote among themselves, so it is not aligned at all
                return None
            bf = cv2.BFMatcher()
            best = None
            for i in sorted(range(len(pages)), key=lambda i: abs(i - k))[:6]:
                kd, dd = self._feat(pages[i])
                if dd is None:
                    continue
                m = [a for a, b in bf.knnMatch(dd, ds, k=2) if a.distance < 0.75 * b.distance]
                if len(m) < 30:
                    continue
                p = np.float32([kd[a.queryIdx].pt for a in m]) * 2
                q = np.float32([ks[a.trainIdx].pt for a in m]) * 2
                Hm, inl = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
                if Hm is not None and (best is None or inl.sum() > best[2]):
                    best = (pages[i], Hm, int(inl.sum()))
                if best is not None and best[2] > 400:
                    break
            if best is None or best[2] < 60:
                return None
            don = cv2.imread(str(best[0]), cv2.IMREAD_GRAYSCALE)
            w = cv2.warpPerspective(don, best[1], (W, H), flags=cv2.INTER_CUBIC, borderValue=0)
            valid = cv2.warpPerspective(np.ones_like(don), best[1], (W, H), flags=cv2.INTER_NEAREST) > 0
            # a known-soft edition only votes (3 px blur): ECC at half resolution is enough for it
            f = 0.5 if len(sh) >= 2 and max(sh) < DN_SHARP - 0.03 else 1.0
            try:
                warp = np.eye(3, dtype=np.float32)
                rs = (lambda a: cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)) if f < 1 else (lambda a: a)
                _, warp = cv2.findTransformECC(rs(cv2.GaussianBlur(src_g, (0, 0), 2)).astype(np.float32),
                                               rs(cv2.GaussianBlur(w, (0, 0), 2)).astype(np.float32), warp,
                                               cv2.MOTION_HOMOGRAPHY,
                                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5),
                                               rs(valid.astype(np.uint8)), 5)
                if f < 1:
                    S_ = np.diag([f, f, 1]).astype(np.float32)
                    warp = np.linalg.inv(S_) @ warp @ S_
                w = cv2.warpPerspective(w, warp, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0)
                valid = cv2.warpPerspective(valid.astype(np.uint8), warp, (W, H),
                                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            except cv2.error:
                pass
            valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            q = donor_quality(donor_tone(w, src_g.astype(np.float32), valid), src_g.astype(np.float32), valid)[0]
            if q > 0:
                sh.append(q)
            return w, valid

        # editions in parallel threads: SIFT matching and ECC release the GIL (each page's
        # features are cached per path, so threads never race on the same entry's creation result)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max(1, min(4, len(self.eds)))) as ex:
            return [r for r in ex.map(one, range(len(self.eds))) if r is not None]


def donor_tone(don, tg, mask):
    """Donor greys mapped onto the source's by a monotone curve fitted on shared art."""
    if mask.sum() < 1000:
        return don
    qs = np.linspace(1, 99, 16)
    a = np.maximum.accumulate(np.percentile(don[mask], qs) + np.arange(16) * 1e-3)
    return np.interp(don.astype(np.float32), a, np.percentile(tg[mask], qs)).clip(0, 255).astype(np.uint8)


def donor_quality(don, tg, mask):
    """(sharpness ratio, fine-detail correlation) of a donor against the source on shared art:
    about (1, 0.95) for the same print at the same resolution."""
    a, b = don.astype(np.float32), tg.astype(np.float32)
    same = mask & (np.abs(cv2.GaussianBlur(a, (0, 0), 2) - cv2.GaussianBlur(b, (0, 0), 2)) < 15)
    if same.sum() < 5000:
        return 0.0, 0.0
    ha, hb = a - cv2.GaussianBlur(a, (0, 0), 2), b - cv2.GaussianBlur(b, (0, 0), 2)
    hf = lambda x: np.abs(x - cv2.GaussianBlur(x, (0, 0), 1.0))[same].mean()
    return float(hf(a) / max(hf(b), 1e-3)), float(np.corrcoef(ha[same], hb[same])[0, 1])


def donor_usable(don, eg, target, tg, voters=()):
    """Target pixels where the donor shows the art the English page shows (2 px blur, agreeing over
    7x7 so a letter's antialiased edge doesn't pass), away from the donor's own lettering: where
    it differs from both the source and the English page, grown by its outline's width."""
    d = don.astype(np.float32)
    db, eb, sb = (cv2.GaussianBlur(x, (0, 0), 2) for x in (d, eg, tg))
    ok = cv2.erode((np.abs(db - eb) < DN_TOL).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    own = ((np.abs(db - sb) > 30) & (np.abs(db - eb) > 30)).astype(np.uint8)
    # a logo's soft white glow fades the art under it by less than that: a donor lighter than both
    # other editions over a wider blur is its own lettering too
    d4, e4, s4 = (cv2.GaussianBlur(x, (0, 0), 4) for x in (d, eg, tg))
    own |= ((d4 - np.maximum(e4, s4)) > 12).astype(np.uint8)
    own = cv2.dilate(cv2.morphologyEx(own, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
    # on paper the donor must be paper too: the faint grey fringe of its own lettering (a few grey
    # levels on a 2 px blur) would otherwise come along as specks
    paper = cv2.GaussianBlur(eg, (0, 0), 1.5) > 235
    ink = cv2.dilate((d < 225).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    use = ok & ~own
    if len(voters) >= 2:
        # where the English page is the odd one out (a removed credit's ghost, a retouch) and two
        # other editions show what this donor shows (3 px blur), the donor's print is the art:
        # every edition letters differently, so agreement is never their lettering. Not over English
        # ink, which is its own lettering
        d3 = cv2.GaussianBlur(d, (0, 0), 3)
        agree = sum(((np.abs(d3 - cv2.GaussianBlur(v.astype(np.float32), (0, 0), 3)) < DN_TOL) & vv).astype(np.uint8)
                    for v, vv in voters)
        cons = (agree >= 2) & (np.abs(db - eb) < DN_CONS)
        use |= cv2.erode(cons.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return target & use & ~(paper & ink)


_GINP = {}
LAST_TIERS = {}  # the last fill_tiers call's masks per tier (debug maps)
CAPTURE = None  # a list to collect synth_holes' real holes with donor truth (benchmarks only)


def ginp_model():
    """The guided inpainter on the best device, or None (no weights, no torch)."""
    if not SY_MODEL or not os.path.exists(SY_MODEL):
        return None
    if SY_MODEL not in _GINP:
        try:
            import torch
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from ginp import GInp
        except ImportError as e:
            print(f"rebuild model off: {e}", flush=True)
            _GINP[SY_MODEL] = None
            return None
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(SY_MODEL, map_location=dev, weights_only=True)
        G = GInp(**ck["cfg"]).to(dev).eval()
        G.load_state_dict(ck["sd"])
        _GINP[SY_MODEL] = (torch, G, dev)
    return _GINP[SY_MODEL]


def model_fill(tg, eg, hole, pad=SY_MODEL_PAD):
    """Grey source page with `hole` filled by the guided inpainter, one crop per group of holes;
    None without the model."""
    m = ginp_model()
    if m is None:
        return None
    torch, G, dev = m
    out = tg.copy()
    H, W = hole.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(hole.astype(np.uint8), np.ones((49, 49), np.uint8)))
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)[None, None]
    for c in range(1, n):
        x, y, w, h, _ = st[c]
        # big groups go in tiles of at most SY_MODEL_TILE px, each seeing `pad` px of print round
        # it and writing only its own core: memory stays bounded on any page
        for ty in range(y, y + h, SY_MODEL_TILE):
            for tx in range(x, x + w, SY_MODEL_TILE):
                cy1, cx1 = min(y + h, ty + SY_MODEL_TILE), min(x + w, tx + SY_MODEL_TILE)
                y0, x0 = max(0, ty - pad), max(0, tx - pad)
                y1, x1 = min(H, cy1 + pad), min(W, cx1 + pad)
                # sizes the network can halve twice
                y1, x1 = y0 + (y1 - y0) // 4 * 4, x0 + (x1 - x0) // 4 * 4
                sl = np.s_[y0:y1, x0:x1]
                hm = hole[sl] & (lab[sl] == c)
                core = np.zeros_like(hm)
                core[ty - y0:cy1 - y0, tx - x0:cx1 - x0] = True
                if not (hm & core).any():
                    continue
                with torch.no_grad():
                    p = G(t(eg[sl]) / 255, t(tg[sl]) / 255, t(hm))[0, 0].float().cpu().numpy() * 255
                # the network's grey level drifts a little: move its low frequencies onto the
                # English page's (blurred offset spread over the hole only); fine detail stays its own
                hf = hm.astype(np.float32)
                num = cv2.GaussianBlur((eg[sl] - p) * hf, (0, 0), SY_MODEL_TONE)
                den = cv2.GaussianBlur(hf, (0, 0), SY_MODEL_TONE)
                p = p + num / np.maximum(den, 1e-3)
                wm = hm & core
                out[sl][wm] = p[wm].round().clip(0, 255)
    return out


def rebuild_ok(fill_g, eg, tg, hole, avoid):
    """Hole pixels whose connected area passes both rebuild checks: at 2.5 px blur the fill still
    shows the English art's structure (drift), and it draws no lines the English art lacks beyond
    what this print shows over the English page on clean print round the hole (`avoid`: not clean)."""
    H, W = hole.shape
    fb = cv2.GaussianBlur(fill_g.astype(np.float32), (0, 0), SY_CHECK)
    ebb = cv2.GaussianBlur(eg, (0, 0), SY_CHECK)
    tb_ = cv2.GaussianBlur(tg, (0, 0), SY_CHECK)
    gfb, gebb, gtb = (np.hypot(cv2.Sobel(a_, cv2.CV_32F, 1, 0), cv2.Sobel(a_, cv2.CV_32F, 0, 1)) for a_ in (fb, ebb, tb_))
    ok = np.zeros((H, W), bool)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8))
    for c in range(1, n2):
        x, y, w, h, _ = st2[c]
        sl2 = np.s_[y:y + h, x:x + w]
        comp = lab2[sl2] == c
        # the two prints' tone levels differ a little (that is what the rebuild fixes), so only the
        # structure left after removing the area's overall offset counts
        dd = (fb[sl2] - ebb[sl2])[comp]
        drift = float(np.abs(dd - np.median(dd)).mean())
        # lines the fill drew that the English art doesn't have (speed-line pieces copied into a
        # dot bubble): gradient of the blurred fill above the English page's
        fake = float(np.maximum(gfb[sl2] - gebb[sl2], 0)[comp].mean())
        # the same excess measured on clean print round the hole: what this print normally shows
        # over the softer English page (stipple keeps grain at this blur, a dot screen doesn't)
        y0r, y1r, x0r, x1r = max(0, y - 30), min(H, y + h + 30), max(0, x - 30), min(W, x + w + 30)
        cm = np.zeros((y1r - y0r, x1r - x0r), np.uint8)
        cm[y - y0r:y - y0r + h, x - x0r:x - x0r + w] = comp
        ringm = (cv2.dilate(cm, np.ones((41, 41), np.uint8)) > 0) & ~avoid[y0r:y1r, x0r:x1r]
        base = float(np.maximum(gtb[y0r:y1r, x0r:x1r] - gebb[y0r:y1r, x0r:x1r], 0)[ringm].mean()) if ringm.sum() > 200 else fake
        if os.environ.get("MT_FBDBG"):
            print(f"check: comp at {x},{y} {w}x{h} px {int(comp.sum())} drift {drift:.1f} fake {fake:.2f} base {base:.2f}", flush=True)
        if drift <= SY_FALLBACK and fake - base <= SY_FAKE:
            ok[sl2][comp] = True
    return ok


def fill_tiers(th, tg, eg, hole, forbid, ink=None, use_model=True, extra=None):
    """Rebuild `hole` by preference, best first by the real-hole benchmark (bench_real: holes where
    a donor edition shows the real print): the model, then the dot-grid lock / patch rebuild; each
    must pass the rebuild checks. `extra`: areas otherwise pasted from the English page (line art,
    solid areas) that only the model may take. Returns (filled image, hole pixels no fill passed
    for, which get the English page, extra pixels the model took)."""
    extra = np.zeros_like(hole) if extra is None else extra
    avoid = forbid | hole | extra
    out = th.copy()
    pf, _ = fill_patches(th, tg, eg, hole, forbid)
    if SY_LOCK:
        pf = lock_screens(th, tg, eg, hole, forbid, pf, ink)
    pg = cv2.cvtColor(pf, cv2.COLOR_BGR2GRAY)
    okp = rebuild_ok(pg, eg, tg, hole, avoid)
    use_p = okp.copy()
    okm = np.zeros_like(hole)
    mf = model_fill(tg, eg, hole | extra) if use_model else None
    if mf is not None:
        okm = rebuild_ok(mf, eg, tg, hole | extra, avoid)
        out[okm] = cv2.cvtColor(mf.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)[okm]
        use_p &= ~okm
    out[use_p] = pf[use_p]
    LAST_TIERS.update(model=okm, patch=use_p)
    return out, hole & ~use_p & ~okm, okm & extra


def synth_holes(th, en_c, alpha, words=None, src_words=None, donors=None):
    """Where the source has its own lettering and the English page shows art, rebuild that art
    from the source print itself instead of pasting the softer upscaled English pixels.

    A hole pixel is one the English page would replace (alpha) where the English page is not
    lettering: lettering is ink or paper with no texture, art is grey or textured. Each square of a
    hole is filled with the nearby source square that best continues the pixels already there and
    whose blurred tone best matches the English page at that spot, so screentone keeps the source
    grain and art keeps the English shapes. Returns (filled source image, hole as float 0..1).
    """
    H, W = alpha.shape
    eg = cv2.cvtColor(en_c, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tg = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tl = cv2.GaussianBlur(tg, (0, 0), SY_SIGMA)
    # Which edition carries the lettering at a differing pixel: the one with ink there. Light blur
    # first, so the two editions' screentone dots don't count as each other's ink.
    tb = cv2.GaussianBlur(tg, (0, 0), 1.5)
    eb = cv2.GaussianBlur(eg, (0, 0), 1.5)
    k3 = np.ones((3, 3), np.uint8)
    # Upscaled screentone is grey blobs; lettering is ink and paper with thin grey edges
    etex = cv2.boxFilter(((eg > 60) & (eg < 200)).astype(np.float32), -1, (7, 7)) > SY_TEX
    # English ink where the source is light: punctuation and sound effects Lens missed, and every
    # letter in a bubble. Never textured: that is the English page's softer screentone
    eink = ((eb < tb - SY_INK) & (eb < 80) & (tb > 140) & ~etex).astype(np.uint8)
    eink = cv2.morphologyEx(eink, cv2.MORPH_OPEN, k3)
    sink = cv2.morphologyEx(((tb < eb - SY_INK) & (tb < 140)).astype(np.uint8), cv2.MORPH_OPEN, k3)
    if src_words is not None:
        sink |= src_words.astype(np.uint8)
    eink |= english_only_ink(tg.astype(np.uint8), eg.astype(np.uint8)).astype(np.uint8)
    if words is not None:
        # inside an English box: its ink and paper, and whatever a white outline encloses (the
        # black stroke of an outlined letter can match dark art)
        # (true paper: light upscaled screentone is near 200 and not an outline)
        wl = (words & (np.abs(eb - tb) > SY_INK) & (eb > 225)).astype(np.uint8)
        wl = cv2.morphologyEx(wl, cv2.MORPH_CLOSE, k3)
        cs, _ = cv2.findContours(wl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(wl, cs, -1, 1, cv2.FILLED)
        wl |= (words & ~etex & ((eb < 100) | (eb > 190))).astype(np.uint8)
        eink |= wl & words.astype(np.uint8)
    # each edition's letters with their outline; English wins where they meet
    letter = cv2.dilate(eink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SY_OUTLINE + 1,) * 2)) > 0
    eletter = letter.copy()  # the English letters with their outline: never replaced by a donor
    sink &= (~letter).astype(np.uint8)
    hole = cv2.dilate(sink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SY_GROW + 1,) * 2)) > 0
    # whatever else differs inside the mask is the source's lettering too (an outlined glyph on dark
    # art is neither clearly darker nor lighter than the English art at every pixel)
    dz = np.abs(cv2.GaussianBlur(tg, (0, 0), 2) - cv2.GaussianBlur(eg, (0, 0), 2)) > SY_DIFF
    dz = cv2.morphologyEx(dz.astype(np.uint8), cv2.MORPH_OPEN, k3)
    hole |= cv2.dilate(dz, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    hole &= (alpha > 0.05) & ~letter
    # where the English page is plain paper or solid black there is no grain to rebuild: it is
    # pasted as is (a bubble's paper), and only holes over textured art are rebuilt from the source
    m1 = cv2.GaussianBlur(eg, (0, 0), 3)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(eg * eg, (0, 0), 3) - m1 * m1, 0))
    plain = (sd < SY_PLAIN) & ((m1 > 200) | (m1 < 50))
    # flat English areas (a bubble: paper and ink, little grey) are pasted whole, with their
    # punctuation and the letters' antialiased edges
    flat = cv2.boxFilter(((eg > 60) & (eg < 200)).astype(np.float32), -1, (21, 21)) < SY_FLAT
    flat &= cv2.boxFilter((eg > 200).astype(np.float32), -1, (21, 21)) > 0.5
    # letters' thick strokes inside a bubble are not white, but the bubble encloses them
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    # only screentone (grey texture on the English page) is rebuilt from the source; clean line
    # art such as speed lines upscales well, and pasting it keeps the lines continuous
    tex = cv2.dilate(etex.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # paper or solid ink on the English page (blurred) has no grain either: a white letter face, a
    # black stroke. Only mid greys, screentone on average, are rebuilt
    eg2 = cv2.GaussianBlur(eg, (0, 0), 2.5)
    grey = (eg2 > 45) & (eg2 < 215)
    grey = cv2.morphologyEx(grey.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    keep_en = (hole & plain) | ((alpha > 0.05) & flat) | (hole & ~tex) | (hole & ~grey)
    letter = letter | keep_en
    hole &= ~keep_en
    # a source glyph sitting on paper (a bubble) has nothing round it to rebuild from: the English
    # page is pasted there. Judge each hole by the source print in a ring round it
    # (paper, not just "no grey": a glyph half on solid black and half on halftone is not on paper)
    spaper = (tg > 200) & ~(cv2.dilate(sink, np.ones((5, 5), np.uint8)) > 0)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8))
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for c in range(1, n_):
        x, y, w, h, _ = st_[c]
        y0, y1, x0, x1 = max(0, y - 14), min(H, y + h + 14), max(0, x - 14), min(W, x + w + 14)
        comp = (lab_[y0:y1, x0:x1] == c).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k) > 0) & (comp == 0)
        if ring.sum() and spaper[y0:y1, x0:x1][ring].mean() > SY_PAPER:
            hole[y0:y1, x0:x1][comp > 0] = False
            letter[y0:y1, x0:x1][comp > 0] = True
    # source squares with any of the source's own lettering in them are no use as fill
    # (the whole lettering mask: a source glyph's white outline is not "source ink", but copying
    # it brings a piece of the glyph back)
    forbid = cv2.dilate(sink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SY_GROW + 1,) * 2)) > 0
    forbid |= alpha > 0.02
    # other editions of the page (same master art, other lettering): wherever one shows the art the
    # English page shows, its real full-res pixels replace both the rebuild and the English paste
    donor = np.zeros((H, W), bool)
    if donors:
        th = th.copy()
        target = (hole | letter) & ~eletter & (alpha > 0.05)
        # plain paper (a bubble's inside) gains nothing from a donor and risks the faint ghost of
        # its own lettering: only art with grey or texture is taken
        target &= cv2.boxFilter((eg > 235).astype(np.float32), -1, (15, 15)) < 0.85
        shared = ~(cv2.dilate((alpha > 0.02).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~hole
        good, same = [], []
        for dg, valid in donors:
            dm = donor_tone(dg, tg, valid & shared)
            sharp, corr = donor_quality(dm, tg, valid & shared)
            if corr >= DN_CORR:  # the same print, soft or not: it can vote
                same.append((dm, valid))
                if sharp >= DN_SHARP:
                    good.append((sharp, dm, valid))
        for sharp, dm, valid in sorted(good, key=lambda t: -t[0]):
            voters = [(v, vv) for v, vv in same if v is not dm]
            u = donor_usable(dm, eg, target, tg, voters) & valid & ~donor
            th[u] = cv2.cvtColor(dm, cv2.COLOR_GRAY2BGR)[u]
            donor |= u
        if donor.any():
            if CAPTURE is not None:  # benchmarks: real holes with real print (the donor) as truth
                CAPTURE.append(dict(tg=tg.copy(), eg=eg.copy(), hole=hole.copy(), forbid=forbid.copy(),
                                    keep=(letter & ~eletter & (alpha > 0.05)).copy(),
                                    donor=donor.copy(), truth=cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)))
            tg = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hole &= ~donor
            letter &= ~donor
    flat_letter = letter
    if os.environ.get("MT_DBG"):
        dbg = th.copy()
        dbg[letter & (alpha > 0.05)] = (dbg[letter & (alpha > 0.05)] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
        dbg[hole] = (dbg[hole] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        rest = (alpha > 0.05) & ~letter & ~hole
        dbg[rest] = (dbg[rest] * 0.6 + np.array([0, 200, 0]) * 0.4).astype(np.uint8)
        cv2.imwrite(os.environ["MT_DBG"], dbg)
    # the rest of the lettering area over art (line art, solid areas, not mostly paper and not the
    # English letters): the model beats the English paste there on the real-hole benchmark too
    mkeep = letter & ~eletter & (alpha > 0.05) & ~donor & ~hole
    mkeep &= cv2.boxFilter((eg > 235).astype(np.float32), -1, (15, 15)) < 0.85
    # never the lettering itself: not in bubbles (flat), not on solid ink or paper (a logo's
    # strokes), not within 6 px of an English letter
    mkeep &= ~flat & ~plain
    mkeep &= ~(cv2.dilate(eletter.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0)
    if SY_MODEL_KEEP and ginp_model() is not None and mkeep.any():
        pass
    else:
        mkeep[:] = False
    if not hole.any() and not mkeep.any():
        whole = donor.astype(np.float32)
        return th.copy(), np.maximum(cv2.GaussianBlur(whole, (0, 0), 1.0), whole), flat_letter
    # preference per hole, best first by the held-out benchmark: donor art (above), the model, the
    # dot-grid lock / patch rebuild, the English page. Each fill must pass the rebuild checks
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SY_GROW + 1,) * 2)
    ink = (cv2.dilate(sink, grow) > 0) | (cv2.dilate(flat_letter.astype(np.uint8), grow) > 0)
    out, bad, took = fill_tiers(th, tg, eg, hole, forbid, ink if os.environ.get("SY_LOCK_INK", "1") == "1" else None,
                                extra=mkeep)
    # no fill looks like the English art there (hatching or lines the source squares can't
    # continue): the English page is pasted instead
    hole &= ~bad
    flat_letter = (flat_letter | bad) & ~took
    hole |= took
    if os.environ.get("MT_SRCMAP"):
        # which tier wrote each pixel: donor cyan, model magenta, source squares yellow, English blue
        sm = (th * 0.4).astype(np.uint8)
        for msk, col in ((donor, (255, 255, 0)), (LAST_TIERS.get("model", donor & False), (255, 0, 255)),
                         (LAST_TIERS.get("patch", donor & False), (0, 255, 255)), (bad, (255, 0, 0))):
            sm[msk] = (sm[msk] * 0.4 + np.array(col) * 0.6).astype(np.uint8)
        cv2.imwrite(os.environ["MT_SRCMAP"], sm)
    hole |= donor
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)
    return out, np.maximum(soft, hole.astype(np.float32)), flat_letter


def transplant_page(th, en_items, debug=None, local=True, stray=True, page=None, words=None,
                    sr_everywhere=False, tone=True, curve=True, src_words=None, exclude=None, rebuild=True,
                    donors=None):
    """Composite the English lettering onto an already level-fixed Thai page.

    en_items: (en, en_sr, Wf, Ws, S, a) per English page, refined by main; en_sr is None without --sr.
    The mask always comes from the original English page, so it does not depend on --sr.
    With --sr, each mask region uses the super-resolved pixels only where the lettering sits on a
    flat background; textured art keeps the Lanczos pixels, which still have its screentone.
    `page` is the output page number, used in the stray-glyph report. `donors`: Donors.for_page
    output (other editions of this page), for the art under the source's lettering.
    Returns (out, en_all, en_valid, mask, stats, sr_regions) with stats = [(max shift, tiles used,
    tiles)] and sr_regions = (regions using the model, regions) or None without --sr.
    """
    out = th.copy()
    H, Wd = th.shape[:2]
    full = np.zeros((H, Wd), np.uint8)
    en_all = th.copy()
    en_valid = np.zeros((H, Wd), np.uint8)
    stats = []
    stray_added = 0
    sr_regions = [0, 0] if any(it[1] is not None for it in en_items) else None
    for j, (en, en_sr, Wf, Ws, S, a) in enumerate(en_items):
        src_rects = [((S * (b["x"] + b["w"] / 2), S * (b["y"] + b["h"] / 2)), (S * b["w"], S * b["h"]),
                      float(np.degrees(b.get("r", 0)))) for b in src_words] if src_words else None
        ms, field, n_stray, wm, swm = text_mask_small(a, en, Ws, local=local, stray=stray,
                                                 words=words[j] if words else None, want_words=True,
                                                 src_rects=src_rects,
                                                 exclude=exclude[j] if exclude else None)
        stray_added += n_stray
        mask = cv2.resize(ms, (Wd, H), interpolation=cv2.INTER_LINEAR)
        en_w = warp_lettering(en, en_sr, Wf, S, (Wd, H))
        # without --sr en_w already is the Lanczos page; with it, keep a Lanczos copy as well
        en_l = warp_lettering(en, None, Wf, S, (Wd, H)) if en_sr is not None else None
        v = cv2.warpAffine(np.full(en.shape[:2], 255, np.uint8), Wf, (Wd, H),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        if field is not None:
            # the field lives in TH-small coords: /S gives TH full-res px, so it lands on en_w
            fdx, fdy, used, total, mx = field
            dx = cv2.resize(fdx, (Wd, H), interpolation=cv2.INTER_CUBIC) / S
            dy = cv2.resize(fdy, (Wd, H), interpolation=cv2.INTER_CUBIC) / S
            en_w = shift_remap(en_w, dx, dy, value=(255, 255, 255))
            if en_l is not None:
                en_l = shift_remap(en_l, dx, dy, value=(255, 255, 255))
            v = shift_remap(v, dx, dy, interp=cv2.INTER_NEAREST)
            stats.append((mx, used, total))
        if en_l is None:
            en_c = clean_lettering(en_w, sharpen=True)
            en_all[v > 0] = en_c[v > 0]
        else:
            en_c = clean_lettering(en_w, sharpen=False)
            en_lc = clean_lettering(en_l, sharpen=True)
            n, lab = cv2.connectedComponents((mask > 127).astype(np.uint8))
            use_sr = (np.ones(max(n, 1), bool) if sr_everywhere
                      else sr_region_choice(n, lab, cv2.cvtColor(en_l, cv2.COLOR_BGR2GRAY)))
            sr_regions[0] += int(np.count_nonzero(use_sr[1:]))
            sr_regions[1] += n - 1
            choice = use_sr[lab]
            en_c = np.where(choice[..., None], en_c, en_lc)
            # the Lens patch reads en_all: Lanczos everywhere, the model only inside flat regions
            en_all[v > 0] = en_lc[v > 0]
            sel = (v > 0) & choice
            en_all[sel] = en_c[sel]
        en_valid |= v
        if curve:
            lut = tone_curve(th, en_c, v, mask)
            if lut is not None:
                en_c = cv2.LUT(en_c, lut)
        if tone:
            en_c = tone_match(en_c, th, mask, v, full > 0)
        compose = os.environ.get("MT_COMPOSE") or ("synth" if rebuild else "old")
        if compose == "old":
            alpha = cv2.GaussianBlur(mask, (0, 0), 1.5 / S).astype(np.float32)[..., None] / 255
        else:
            alpha = local_alpha(th, en_c, mask, v)
            if compose == "synth":
                up = lambda m_: (cv2.resize(m_, (Wd, H), interpolation=cv2.INTER_LINEAR) > 127) if m_ is not None else None
                filled, hole, letter = synth_holes(out, en_c, alpha, up(wm), up(swm), donors)
                out = (out * (1 - hole[..., None]) + filled * hole[..., None]).astype(np.uint8)
                # elsewhere the English page only brings its lettering; the rest stays source print
                letter = cv2.GaussianBlur(letter.astype(np.float32), (0, 0), 1.0)
                # English letters take the whole (soft) mask, not only where the blurred editions
                # differ: an ellipsis dot on screentone barely moves the blurred average
                msoft = cv2.GaussianBlur(mask, (0, 0), 1.5 / S).astype(np.float32) / 255
                alpha = np.maximum(alpha, msoft) * letter * (1 - hole)
            alpha = alpha[..., None]
        out = (out * (1 - alpha) + en_c * alpha).astype(np.uint8)
        full = np.maximum(full, mask)
    if debug is not None:
        dbg = th.copy()
        sel = full > 127
        dbg[sel] = (dbg[sel] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        cv2.imwrite(str(debug), dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if stray and page is not None:
        print(f"stray glyphs: page {page:03d}, {stray_added} added")
    return out, en_all, en_valid, full, stats, (tuple(sr_regions) if sr_regions else None)


THAI = re.compile("[\u0e00-\u0e7f]")
LENS = Path(__file__).with_name("lens_scan.mjs")


class EnglishWords:
    """Lens-OCR the English pages, upscaled `scale`x so small sound effects are read.

    Runs in the background (node subprocess) while the pages are upscaled; `result()` waits and
    returns {path: [Latin-script line boxes in EN px, with rotation r]}, or None if Lens failed.
    """

    def __init__(self, paths, scale=2, script=LATIN):
        import tempfile
        self.scale = scale
        self.script = script
        self.found = None
        self.dir = tempfile.TemporaryDirectory(prefix="mt_words_")
        self.ups = {}
        for i, p in enumerate(paths):
            up = str(Path(self.dir.name) / f"{i:03d}.png")
            cv2.imwrite(up, cv2.resize(read(p), None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4))
            self.ups[up] = p
        self.out = open(Path(self.dir.name) / "words.json", "w+")
        self.proc = subprocess.Popen(["node", str(LENS), *self.ups], stdout=self.out,
                                     stderr=subprocess.PIPE, text=True, cwd=LENS.parent)

    def result(self):
        if self.found is not None:
            return self.found or None
        self.found = self._result() or {}
        return self.found or None

    def _result(self):
        _, err = self.proc.communicate()
        try:
            if self.proc.returncode != 0:
                print(f"lens word pass failed, skipping: {err.strip()[-300:]}", file=sys.stderr)
                return None
            self.out.seek(0)
            data = json.load(self.out)
        finally:
            self.out.close()
            self.dir.cleanup()
        sc = self.scale
        return {self.ups[up]: [{"text": t["text"], "x": t["x"] / sc, "y": t["y"] / sc, "w": t["w"] / sc,
                                "h": t["h"] / sc, "r": t.get("r", 0)} for t in segs if self.script.search(t["text"])]
                for up, segs in data.items()}


END_PLATE = re.compile(r"to be continued|next chapter|continued|final chapter|the end", re.I)
# the source edition's own end line ("À suivre !"), which the English plate used to cover
SRC_END = re.compile(r"suivre|continuar|continua|fortsetzung|ติดตาม|bersambung|продолжение|còn tiếp", re.I)



def end_plate(en, segs):
    """EN-px rects of the end-of-chapter plate ("To be continued!") on an English last page.

    MANGA Plus adds it to the English page only; where it sits and how it looks varies by series,
    so it is found by its text: the Lens line plus the dark plate behind it.
    """
    g = cv2.cvtColor(en, cv2.COLOR_BGR2GRAY)
    n, lab = cv2.connectedComponents((g < 70).astype(np.uint8))
    out = []
    for sg in segs:
        if not END_PLATE.search(sg["text"]):
            continue
        x, y, w, h = (int(round(sg[k])) for k in ("x", "y", "w", "h"))
        th_ = max(h, 8)
        x0, y0 = max(0, x - 2 * th_), max(0, y - th_)
        x1, y1 = min(g.shape[1], x + w + 2 * th_), min(g.shape[0], y + h + th_)
        ids = np.unique(lab[y:y + h, x:x + w])
        ids = ids[ids > 0]
        reg = np.isin(lab[y0:y1, x0:x1], ids)
        bx0, by0, bx1, by1 = x, y, x + w, y + h
        if reg.any():
            ys, xs = np.nonzero(reg)
            bx0, by0 = min(bx0, x0 + xs.min()), min(by0, y0 + ys.min())
            bx1, by1 = max(bx1, x0 + xs.max() + 1), max(by1, y0 + ys.max() + 1)
        pad = max(4, th_ // 3)  # the plate's white rim
        out.append((bx0 - pad, by0 - pad, bx1 - bx0 + 2 * pad, by1 - by0 + 2 * pad))
    return out


def norm_text(s):
    """Letters and digits only, lower case (accents kept): 'Tu es QUOI ?!' -> 'tuesquoi'."""
    return re.sub(r"[\W_]", "", s.lower())


LEFTOVER_SIM = 0.8  # a Latin-script source line read again this closely at its own spot is left over


def latin_leftover(seg, src_segs, en_blob):
    """A Latin-script source line (French, Spanish...) that Lens still reads on the output page.

    Script can't tell French from English, so: the output line's text must match a source line that
    sits at the same spot, and must not appear on the English page (names, 'ICHI!!').
    """
    t = norm_text(seg["text"])
    if len(t) < 3 or t in en_blob:
        return False
    cx, cy = seg["x"] + seg["w"] / 2, seg["y"] + seg["h"] / 2
    for s in src_segs:
        g = max(s["h"], seg["h"]) / 2
        if not (s["x"] - g < cx < s["x"] + s["w"] + g and s["y"] - g < cy < s["y"] + s["h"] + g):
            continue
        st = norm_text(s["text"])
        if len(st) < 3 or st in en_blob:
            continue
        if (len(t) >= 4 and t in st) or difflib.SequenceMatcher(None, t, st).ratio() >= LEFTOVER_SIM:
            return True
    return False


ART_DIFF = 50       # blurred grey difference that counts as "not the same art"
ART_MIN_FRAC = 0.04  # a box where less than this fraction differs from the English page is shared art


def shared_art(img, en_all, en_valid, seg):
    """True when the page already matches the English page inside the box: Lens read the same art
    (a row of triangles as 'AAA') on both editions, so it isn't leftover source text."""
    x0, y0 = max(0, int(seg["x"])), max(0, int(seg["y"]))
    x1, y1 = int(seg["x"] + seg["w"]) + 1, int(seg["y"] + seg["h"]) + 1
    if x1 <= x0 or y1 <= y0:
        return False
    v = en_valid[y0:y1, x0:x1] > 0
    if v.mean() < 0.5:
        return False
    g = lambda im: cv2.GaussianBlur(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
    d = np.abs(g(img) - g(en_all)) > ART_DIFF
    return float(d[v].mean()) < ART_MIN_FRAC


def lens_residue(paths, latin=None):
    """OCR pages with Google Lens; return {path: [boxes of lines that are still source text]}.

    Thai source: lines containing Thai. Latin-script source: `latin` maps each path to
    (source page Lens lines, normalized English page text) for `latin_leftover`.
    """
    r = subprocess.run(["node", str(LENS), *map(str, paths)], capture_output=True, text=True,
                       cwd=LENS.parent)
    if r.returncode != 0:
        print(f"lens pass failed, skipping: {r.stderr.strip()[-300:]}", file=sys.stderr)
        return {}
    data = json.loads(r.stdout)
    if latin is not None:
        return {p: [s for s in segs if latin_leftover(s, *latin.get(p, ([], "")))] for p, segs in data.items()}
    return {p: [s for s in segs if THAI.search(s["text"])] for p, segs in data.items()}


TINY_BOX = 20  # px; a one-glyph box smaller than this on both sides is art, not lettering


def tiny_detection(seg, min_box=TINY_BOX):
    """One Thai character in a box under `min_box` px on both sides: Lens read an art shape as a glyph."""
    return len(THAI.findall(seg["text"])) == 1 and seg["w"] < min_box and seg["h"] < min_box


def verify_pages(files, min_box=TINY_BOX, latin=None, results=None):
    """Re-OCR the patched pages; return ([remaining line, ...], ignored tiny detection count).

    Lines are dicts with page/text/x/y/w/h, sorted by page and position. Returns (None, 0) when
    the Lens pass fails, so a failed OCR is never reported as "no Thai left".
    """
    residue = lens_residue(list(files), latin)
    if not residue:
        return None, 0
    remaining, ignored = [], 0
    for f, boxes in residue.items():
        img = cv2.imread(f) if latin is not None and results else None
        for b in boxes:
            if latin is None and tiny_detection(b, min_box):
                ignored += 1
                continue
            if img is not None and shared_art(img, *results[files[f]], b):
                ignored += 1
                continue
            remaining.append({"page": files[f], "text": b["text"], "x": int(b["x"]),
                              "y": int(b["y"]), "w": int(b["w"]), "h": int(b["h"])})
    remaining.sort(key=lambda r: (r["page"], r["y"], r["x"]))
    return remaining, ignored


def patch_residue(out, en_all, en_valid, boxes, pad=8):
    for b in boxes:
        x0, y0 = max(0, int(b["x"]) - pad), max(0, int(b["y"]) - pad)
        x1, y1 = int(b["x"] + b["w"]) + pad, int(b["y"] + b["h"]) + pad
        sel = en_valid[y0:y1, x0:x1] > 0
        out[y0:y1, x0:x1][sel] = en_all[y0:y1, x0:x1][sel]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("en_dir")
    ap.add_argument("th_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--debug", action="store_true", help="also write mask overlays")
    ap.add_argument("--src-lang", default="th",
                    help="language of the high-res source edition (default: th). Any other value is "
                         "treated as Latin script (fr, es...): leftover source text is then found by "
                         "matching Lens lines on the source page instead of by script")
    ap.add_argument("--no-lens", action="store_true", help="skip the Google Lens leftover-Thai check")
    ap.add_argument("--verify", action="store_true",
                    help="re-OCR the patched pages with Lens and report Thai lines that are still "
                         "there (implies the Lens step; skipped with --no-lens)")
    ap.add_argument("--black", type=int, metavar="N", help="Thai black point for the levels fix (default: measured)")
    ap.add_argument("--min-gain", type=float, default=1.25,
                    help="skip the transplant when Thai is less than this many times the English resolution")
    ap.add_argument("--no-black-fix", action="store_true", help="leave Thai black levels untouched")
    ap.add_argument("--no-local-align", action="store_true",
                    help="skip the per-tile local translation on top of the global affine "
                         "(panels the Thai edition re-composed then get masked whole)")
    ap.add_argument("--no-tone", action="store_true",
                    help="don't match each patch's brightness to the Thai print around it")
    ap.add_argument("--no-rebuild", action="store_true",
                    help="paste the whole lettering mask from the English page (old behaviour) instead of "
                         "only its letters, with the source's own lettering rebuilt from its print")
    ap.add_argument("--no-curve", action="store_true",
                    help="don't map the pasted English greys to the source print (a curve learned "
                         "from art both editions share; upscaled lines stay grey and thin without it)")
    ap.add_argument("--no-words", action="store_true",
                    help="don't Lens-OCR the English pages for word boxes (small sound effects on "
                         "screentone may then lose letters); also off with --no-lens")
    ap.add_argument("--no-stray", action="store_true",
                    help="don't extend the lettering mask to Thai glyphs that stick out beyond the "
                         "English text's area (a longer Thai line's last glyphs survive then)")
    ap.add_argument("--donor", action="append", default=[], metavar="DIR",
                    help="another language edition of the source chapter (repeatable): where it shows "
                         "the art under the source's lettering, its full-res pixels are used there")
    ap.add_argument("--sr", metavar="MODEL",
                    help=f"super-resolve the English lettering with an anime model (default: off). "
                         f"Recommended: anime6b. One of {', '.join(MODELS)}, or a spandrel "
                         f".pth/.safetensors path; weights download to {MODEL_DIR} on first use. "
                         f"Needs spandrel (+ torch for a GPU)")
    a = ap.parse_args(argv)

    en_pages, th_pages = list_pages(a.en_dir), list_pages(a.th_dir)
    if not en_pages or not th_pages:
        sys.exit("no pages found")
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    en_feats = [Feat(read(p)) for p in en_pages]
    th_feats = [Feat(read(p)) for p in th_pages]
    pairs = pair_pages(en_feats, th_feats)

    by_th = {}
    for i, k, M, n in pairs:
        status = f"-> {th_pages[k].name} ({n} inliers)" if k is not None else f"UNMATCHED ({n})"
        print(f"{en_pages[i].name} {status}")
        if k is not None:
            by_th.setdefault(k, []).append((i, en_feats[i].img, M))

    # Thai pixels per English pixel. Near 1 means the English edition is already full resolution
    # (often the same or a different print scan), so transplanting gains nothing and risks damage.
    scales = [float(np.hypot(M[0, 0], M[1, 0])) for _, k, M, _ in pairs if k is not None]
    scale = float(np.median(scales)) if scales else 0.0
    if scales and scale < a.min_gain:
        print(f"English already full resolution (scale {scale:.2f} < {a.min_gain}): "
              f"using the English pages unchanged")
        for i, p in enumerate(en_pages):
            cv2.imwrite(str(out / f"{i:03d}.png"), en_feats[i].img)
        print(f"wrote {len(en_pages)} pages to {out}")
        return
    print(f"resolution gain: {scale:.2f}x")

    sr = SuperRes(a.sr) if a.sr else None
    donors = Donors(a.donor) if a.donor and not a.no_rebuild else None
    if donors:
        print(f"donor editions: {len(a.donor)} ({', '.join(str(len(e)) for e in donors.eds)} pages)")

    results = {}
    prep = {}  # th page index -> [(en index, en, Wf, Ws, S, a)]
    for k, items in by_th.items():
        th = th_feats[k].img
        prep[k] = [(i, en, *refine(th, en, M)) for i, en, M in items]

    used = sorted({i for k in prep for i, *_ in prep[k]})
    # Lens reads the English pages in the background while the GPU upscales them
    lens_words = EnglishWords([en_pages[i] for i in used]) if not (a.no_lens or a.no_words) else None
    # A Latin-script source can't be told from English by script: read its own lines once, to
    # recognise them later on the output
    latin_src = a.src_lang != "th"
    # Every source page is read too: its own lines join the lettering mask, so letters too faint
    # to differ much from the English page (small sound effects on screentone) still go
    src_lines = (EnglishWords([th_pages[k] for k in sorted(prep)], scale=1, script=LATIN if latin_src else THAI)
                 if not a.no_lens else None)

    samples = [black_samples(a, en, Ws) for k in sorted(prep) for _, en, Wf, Ws, S, a in prep[k]]
    if a.no_black_fix:
        B, src, n = 0, "none", 0
    elif a.black is not None:
        B, src, n = max(0, min(254, a.black)), "override", 0
    else:
        B, src, n = black_point(np.concatenate(samples) if samples else np.zeros(0, np.uint8),
                                [cv2.cvtColor(f.img, cv2.COLOR_BGR2GRAY) for f in th_feats])
        B = max(0, min(60, B))
    print(f"black point: {B} (source: {src}, {n} samples)")
    lut = levels_lut(B)

    # A manga model redraws a regular halftone grid convincingly, so then it gets all lettering and
    # each patch's brightness is matched to the Thai print. Random stipple it turns into fine soft
    # dots, so there it only gets flat regions (bubbles), like the anime models.
    regular = False
    if sr and sr.screentone:
        per = halftone_periodicity([cv2.cvtColor(f.img, cv2.COLOR_BGR2GRAY) for f in th_feats])
        regular = per >= HALFTONE_REGULAR
        print(f"screentone: {'regular halftone' if regular else 'random stipple'} (periodicity {per:.0f}): "
              + ("model on all lettering, brightness matched" if regular else "model in bubbles only"))

    # Upscale every English page once, already shrunk to the Thai scale (~1.8x), so the 4x output
    # isn't kept around; spread halves share their English page.
    # A worker thread runs the GPU while the main thread composites earlier pages (torch and
    # OpenCV both release the GIL), so a chapter takes about as long as its upscaling alone.
    sr_pages = {}
    sr_stats = {"time": 0.0, "peak": 0}
    if sr:
        from concurrent.futures import ThreadPoolExecutor

        def upscale_one(i, en, S):
            up = sr.upscale(en)
            sr_stats["time"] += sr.last_time
            sr_stats["peak"] = max(sr_stats["peak"], sr.peak)
            print(f"sr: page {i:03d} upscaled in {sr.last_time:.2f}s, peak {sr.peak / 2**20:.0f} MiB")
            shrink = en.shape[1] / up.shape[1] / S
            return cv2.resize(up, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)

        sr_pool = ThreadPoolExecutor(max_workers=1)
        for k in sorted(prep):
            for i, en, Wf, Ws, S, asc in prep[k]:
                if i not in sr_pages:
                    sr_pages[i] = sr_pool.submit(upscale_one, i, en, S)
        sr_pool.shutdown(wait=False)

    words = None
    if lens_words is not None:
        found = lens_words.result()
        if found is not None:
            words = {i: found.get(en_pages[i], []) for i in used}
            print(f"lens words: {sum(len(v) for v in words.values())} English line(s) on {len(used)} page(s)")
    plates = {}
    last = len(en_pages) - 1
    if words and last in words:
        plates[last] = end_plate(en_feats[last].img, words[last])
        words[last] = [w for w in words[last] if not END_PLATE.search(w["text"])]
        if plates[last]:
            print(f"end plate: {len(plates[last])} on English page {last:03d}, left out")

    src_found = (src_lines.result() or {}) if src_lines is not None else {}
    if src_lines is not None:
        print(f"lens source lines: {sum(len(v) for v in src_found.values())} on {len(src_found)} page(s)")
    clip_num = clip_den = 0
    for k, p in enumerate(th_pages):
        th = th_feats[k].img
        th_l = cv2.LUT(th, lut)
        dbg = out / f"debug_{k:03d}.jpg" if a.debug else None
        full = None
        if k in prep:
            # where the source prints its own end line ("À suivre !"), the English plate covers it
            src_end = any(SRC_END.search(sg["text"]) for sg in src_found.get(th_pages[k], []))
            if src_end and any(plates.get(i) for i, *_ in prep[k]):
                print(f"end plate: page {k:03d} has the source's own end line, English plate kept over it")
            items = []
            for i, en, Wf, Ws, S, asc in prep[k]:
                en_sr = sr_pages[i].result() if i in sr_pages else None
                items.append((en, en_sr, Wf, Ws, S, cv2.LUT(asc, lut)))
            if os.environ.get("MT_DUMP"):  # dev: save one page's compositing inputs
                import pickle
                with open(Path(os.environ["MT_DUMP"]) / f"page_{k:03d}.pkl", "wb") as fh:
                    pickle.dump((th_l, items, [words[i] for i, *_ in prep[k]] if words else None,
                                 regular, th_pages[k].name, src_found.get(th_pages[k], []),
                                 [plates.get(i) for i, *_ in prep[k]]), fh)
            res, en_all, en_valid, full, lstats, sregions = transplant_page(
                th_l, items, dbg, local=not a.no_local_align,
                stray=not a.no_stray, page=k,
                words=[words[i] for i, *_ in prep[k]] if words else None,
                sr_everywhere=regular, tone=regular and not a.no_tone, curve=not a.no_curve,
                src_words=None if a.no_words else src_found.get(th_pages[k]),
                exclude=[None if src_end else plates.get(i) for i, *_ in prep[k]], rebuild=not a.no_rebuild,
                donors=donors.for_page(cv2.cvtColor(th_l, cv2.COLOR_BGR2GRAY), k) if donors else None)
            if lstats:
                shift = max(s for s, _, _ in lstats)
                ku, tt = sum(u for _, u, _ in lstats), sum(t for _, _, t in lstats)
                print(f"local align: page {k:03d}, max shift {shift:.1f} px, {ku}/{tt} tiles used")
            if sregions:
                print(f"sr regions: page {k:03d}, {sregions[0]} of {sregions[1]} use the model")
            results[k] = (en_all, en_valid)
            del items
        else:
            res = th_l
        if B > 0:
            g = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
            outside = full == 0 if full is not None else np.ones(g.shape, bool)
            # Only solid areas clearly darker than the black point count: 1-2 px specks below B are
            # JPEG noise and line edges around the flat black fill, which clipping cannot harm.
            dark = ((cv2.GaussianBlur(g, (5, 5), 0) < B - 6) & outside).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            clip_num += int(np.count_nonzero(dark))
            clip_den += int(np.count_nonzero(outside))
        cv2.imwrite(str(out / f"{k:03d}.png"), res)  # lossless; packing step can recompress

    clip = 100.0 * clip_num / clip_den if (B > 0 and clip_den) else 0.0
    print(f"black clip: {clip:.2f}% of non-lettering pixels are solid areas darker than the black point")
    if clip > 0.5:
        print(f"WARNING: black point {B} may crush shadow detail: {clip:.2f}% of non-lettering pixels "
              f"({clip_num} px) are solid areas darker than it")

    if not a.no_lens and results:
        files = {str(out / f"{k:03d}.png"): k for k in results}
        latin = None
        if latin_src and src_lines is not None:
            found = src_found
            latin = {}
            for f, k in files.items():
                en_blob = "|".join(norm_text(w["text"]) for i, *_ in prep[k] for w in (words or {}).get(i, []))
                latin[f] = (found.get(th_pages[k], []), en_blob)
        residue = lens_residue(list(files), latin)
        if latin is not None:
            for f in residue:
                img = cv2.imread(f)
                residue[f] = [b for b in residue[f] if not shared_art(img, *results[files[f]], b)]
        for f, boxes in residue.items():
            if boxes:
                k = files[f]
                print(f"page {k:03d}: patching {len(boxes)} leftover source line(s): "
                      + ", ".join(b["text"][:20] for b in boxes))
                img = cv2.imread(f)
                patch_residue(img, *results[k], boxes)
                cv2.imwrite(f, img)
        if a.verify:
            remaining, ignored = verify_pages(files, latin=latin, results=results)
            if remaining is None:
                print("verify: Lens pass failed, results unknown")
            else:
                pages = len({r["page"] for r in remaining})
                print(f"verify: {len(remaining)} source line(s) remain on {pages} page(s)")
                for r in remaining:
                    print(f'verify: page {r["page"]:03d}: "{r["text"]}" at '
                          f'{r["x"]},{r["y"]},{r["w"]},{r["h"]}')
                print(f"verify: ignored {ignored} tiny detection(s)")
    print(f"wrote {len(th_pages)} pages to {out}")
    if sr:
        print(f"sr: {sr.name} on {'cuda' if sr.cuda else 'cpu'}: {sr_stats['time']:.1f}s of upscaling "
              f"for {sum(len(v) for v in prep.values())} pages, peak {sr_stats['peak'] / 2**20:.0f} MiB VRAM")


if __name__ == "__main__":
    main()
