#!/usr/bin/env python3
"""Transplant English lettering from a low-res MANGA Plus scan onto the high-res Thai scan.

Usage: transplant.py EN_CHAPTER_DIR TH_CHAPTER_DIR OUT_DIR [--debug] [--sr MODEL]
"""
import argparse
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


def text_mask_small(a, en, W, debug=False, local=True, stray=True, art_text=False):
    """Lettering difference mask at EN resolution, in TH-small coordinates.

    With `local`, the warped English page (and its valid mask) is first pulled into place by the
    per-tile translation field, so a locally re-composed panel matches instead of being masked.
    With `stray`, glyphs of a longer Thai line that stick out beyond the mask are added to it.
    With `art_text`, each mask component is classified by the flat measure of `sr_region_choice`:
    lettering on a flat background (a bubble) keeps the wide neighbourhood; SFX and captions drawn
    over art get a tight mask instead, so the sharp Thai screentone around them is not replaced by
    soft upscaled art.
    Returns (mask, field, stray components added, art, info): field is (dx, dy, used, total, max
    shift) in TH-small px or None, art is the art-text region at EN resolution (or None), info is
    {'regions', 'total', 'old', 'new', 'page'} mask-area counts in TH-small px, or None.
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
    # replace the whole neighbourhood of each text block, so faint Thai marks (tone marks, AA) can't survive
    keep = cv2.dilate(seeds, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    keep[valid == 0] = 0
    wide = keep.copy()  # the wide neighbourhood before stray glyphs: the "old" mask area
    added = 0
    if stray:
        added = grow_stray(da - db, db, valid, keep)
        keep[valid == 0] = 0
    art, info = None, None
    if art_text:
        # classify the final components (stray glyphs included): a component of the wide mask that
        # sits on screentone or hatching is art text, a bubble or caption box is flat
        n, lab = cv2.connectedComponents((keep > 127).astype(np.uint8))
        # the same flat measure as --sr, but on the ring (the component minus its lettering seeds):
        # a bubble's ring is flat white, a sound effect's ring is screentone or hatching
        choice = sr_region_choice(n, lab, b, exclude=seeds)
        art_ids = ~choice
        art_ids[0] = False
        old_px = int(np.count_nonzero(keep))
        if art_ids.any():
            region = art_ids[lab]
            # faint Thai marks and AA live just outside the seeds, so take the sensitive diff; a
            # stray glyph (added above) counts as a seed even where the 2x2 open thinned it away
            sens = (diff > ART_SENSITIVE).astype(np.uint8) * 255
            sens[cv2.erode(valid, np.ones((7, 7), np.uint8)) == 0] = 0
            sens = cv2.morphologyEx(sens, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            stray_px = (keep > 0) & (wide == 0)
            base = ((seeds > 0) | (sens > 0) | stray_px) & region
            tight = cv2.dilate(base.astype(np.uint8) * 255,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                         (ART_TIGHT_DILATE, ART_TIGHT_DILATE)))
            keep = np.where(region, tight, keep).astype(np.uint8)
            art = region.astype(np.uint8) * 255
        info = {"regions": int(art_ids.sum()), "total": n - 1, "old": old_px,
                "new": int(np.count_nonzero(keep)), "page": h * w}
    keep[valid == 0] = 0
    return keep, field, added, art, info


SR_FLAT = 0.80  # share of near-white/near-black Lanczos pixels that means a flat background
ART_SENSITIVE = 55   # diff threshold for the tight art-text mask at EN resolution (seeds use 90)
ART_TIGHT_DILATE = 5  # px at EN resolution: the tight mask grows this much past the sensitive pixels
ART_FEATHER = 1.5    # px at full resolution: blur of the near-white/near-black lettering weight


def sr_region_choice(n, lab, gray, exclude=None):
    """Per mask component: is the lettering on a flat background (use the model) or on art?

    A speech bubble or caption box is near-white (or the lettering is solid black) around the text,
    so most Lanczos pixels sit at one extreme. Sound effects and captions drawn over screentone or
    stipple keep those midtones, and the anime model would smooth them into a flat blotch, so those
    regions keep the Lanczos pixels. With `exclude`, those pixels (the lettering seeds) are left out
    of the measure, so only the ring around the lettering counts. Returns a bool per label; label 0
    is the soft fringe of a blurred mask edge, outside every component, and keeps the model so a
    page whose regions all use it stays byte-identical to --sr without this split.
    """
    choice = np.ones(max(n, 1), bool)
    for c in range(1, n):
        choice[c] = False
        sel = lab == c
        if exclude is not None:
            sel = sel & (exclude == 0)
        vals = gray[sel]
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
    page = cv2.resize(en_sr, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(page, sr_map(Wf, f, shrink), size,
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(255, 255, 255))


def transplant_page(th, en_items, debug=None, local=True, stray=True, page=None, art_text=False):
    """Composite the English lettering onto an already level-fixed Thai page.

    en_items: (en, en_sr, Wf, Ws, S, a) per English page, refined by main; en_sr is None without --sr.
    The mask always comes from the original English page, so it does not depend on --sr.
    With --sr, each mask region uses the super-resolved pixels only where the lettering sits on a
    flat background; textured art keeps the Lanczos pixels, which still have its screentone.
    `page` is the output page number, used in the stray-glyph and art-text reports.
    With `art_text`, lettering on art gets a tight mask and per-pixel art-friendly pixels: only the
    near-white/near-black lettering pixels come from the model (or cleaned Lanczos), the rest stays
    plain Lanczos, so the screentone keeps its texture. Bubbles are unchanged.
    Returns (out, en_all, en_valid, mask, stats, sr_regions, art_stats) with stats = [(max shift,
    tiles used, tiles)], sr_regions = (regions using the model, regions) or None without --sr, and
    art_stats = {'regions', 'total', 'old', 'new', 'page'} or None without art text.
    Output is byte-identical to the art_text=False path when art_text is False.
    """
    out = th.copy()
    H, Wd = th.shape[:2]
    full = np.zeros((H, Wd), np.uint8)
    en_all = th.copy()
    en_valid = np.zeros((H, Wd), np.uint8)
    stats = []
    stray_added = 0
    art_stats = {"regions": 0, "total": 0, "old": 0, "new": 0, "page": 0} if art_text else None
    sr_regions = [0, 0] if any(it[1] is not None for it in en_items) else None
    for en, en_sr, Wf, Ws, S, a in en_items:
        ms, field, n_stray, art_ms, ainfo = text_mask_small(
            a, en, Ws, local=local, stray=stray, art_text=art_text)
        stray_added += n_stray
        if art_stats is not None and ainfo is not None:
            for key in art_stats:
                art_stats[key] += ainfo[key]
        mask = cv2.resize(ms, (Wd, H), interpolation=cv2.INTER_LINEAR)
        art_full = (cv2.resize(art_ms, (Wd, H), interpolation=cv2.INTER_LINEAR)
                    if art_ms is not None else None)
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
            hi, plain = en_c, en_w
            en_all[v > 0] = en_c[v > 0]
        else:
            en_c = clean_lettering(en_w, sharpen=False)
            en_lc = clean_lettering(en_l, sharpen=True)
            n, lab = cv2.connectedComponents((mask > 127).astype(np.uint8))
            use_sr = sr_region_choice(n, lab, cv2.cvtColor(en_l, cv2.COLOR_BGR2GRAY))
            sr_regions[0] += int(np.count_nonzero(use_sr[1:]))
            sr_regions[1] += n - 1
            choice = use_sr[lab]
            hi, plain = en_c, en_l
            en_c = np.where(choice[..., None], en_c, en_lc)
            # the Lens patch reads en_all: Lanczos everywhere, the model only inside flat regions
            en_all[v > 0] = en_lc[v > 0]
            sel = (v > 0) & choice
            en_all[sel] = en_c[sel]
        if art_full is not None:
            # art text keeps the Lanczos screentone; only the near-white/near-black lettering pixels
            # come from the model (or cleaned Lanczos), so ink and outline stay crisp, art stays sharp
            g = cv2.cvtColor(plain, cv2.COLOR_BGR2GRAY)
            w = cv2.GaussianBlur(((g < 40) | (g > 225)).astype(np.float32), (0, 0), ART_FEATHER)
            ys, xs = np.nonzero(art_full > 127)
            if ys.size:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                ws = w[y0:y1, x0:x1, None]
                blend = (hi[y0:y1, x0:x1].astype(np.float32) * ws
                         + plain[y0:y1, x0:x1].astype(np.float32) * (1 - ws))
                mix = np.clip(blend, 0, 255).astype(np.uint8)
                en_c = en_c.copy()
                en_c[y0:y1, x0:x1] = np.where(art_full[y0:y1, x0:x1, None] > 127, mix,
                                              en_c[y0:y1, x0:x1])
                sel = (v > 0) & (art_full > 127)
                en_all[sel] = en_c[sel]
        en_valid |= v
        alpha = cv2.GaussianBlur(mask, (0, 0), 1.5 / S).astype(np.float32)[..., None] / 255
        out = (out * (1 - alpha) + en_c * alpha).astype(np.uint8)
        full = np.maximum(full, mask)
    if debug is not None:
        dbg = th.copy()
        sel = full > 127
        dbg[sel] = (dbg[sel] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        cv2.imwrite(str(debug), dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if stray and page is not None:
        print(f"stray glyphs: page {page:03d}, {stray_added} added")
    if art_stats and page is not None and art_stats["total"] and art_stats["page"]:
        print(f"art text: page {page:03d}, {art_stats['regions']} of {art_stats['total']} regions, "
              f"mask {100.0 * art_stats['old'] / art_stats['page']:.1f}% -> "
              f"{100.0 * art_stats['new'] / art_stats['page']:.1f}% of page")
    return out, en_all, en_valid, full, stats, (tuple(sr_regions) if sr_regions else None), art_stats


THAI = re.compile("[\u0e00-\u0e7f]")
LENS = Path(__file__).with_name("lens_scan.mjs")


def lens_residue(paths):
    """OCR pages with Google Lens; return {path: [boxes of lines that still contain Thai]}."""
    r = subprocess.run(["node", str(LENS), *map(str, paths)], capture_output=True, text=True,
                       cwd=LENS.parent)
    if r.returncode != 0:
        print(f"lens pass failed, skipping: {r.stderr.strip()[-300:]}", file=sys.stderr)
        return {}
    data = json.loads(r.stdout)
    return {p: [s for s in segs if THAI.search(s["text"])] for p, segs in data.items()}


TINY_BOX = 20  # px; a one-glyph box smaller than this on both sides is art, not lettering


def tiny_detection(seg, min_box=TINY_BOX):
    """One Thai character in a box under `min_box` px on both sides: Lens read an art shape as a glyph."""
    return len(THAI.findall(seg["text"])) == 1 and seg["w"] < min_box and seg["h"] < min_box


def verify_pages(files, min_box=TINY_BOX):
    """Re-OCR the patched pages; return ([remaining line, ...], ignored tiny detection count).

    Lines are dicts with page/text/x/y/w/h, sorted by page and position. Returns (None, 0) when
    the Lens pass fails, so a failed OCR is never reported as "no Thai left".
    """
    residue = lens_residue(list(files))
    if not residue:
        return None, 0
    remaining, ignored = [], 0
    for f, boxes in residue.items():
        for b in boxes:
            if tiny_detection(b, min_box):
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
    ap.add_argument("--no-lens", action="store_true", help="skip the Google Lens leftover-Thai check")
    ap.add_argument("--no-art-text", action="store_true",
                    help="old behaviour: one wide neighbourhood around every lettering region, "
                         "bubble or not (lettering on art then replaces a patch of sharp screentone)")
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
    ap.add_argument("--no-stray", action="store_true",
                    help="don't extend the lettering mask to Thai glyphs that stick out beyond the "
                         "English text's area (a longer Thai line's last glyphs survive then)")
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

    results = {}
    prep = {}  # th page index -> [(en index, en, Wf, Ws, S, a)]
    for k, items in by_th.items():
        th = th_feats[k].img
        prep[k] = [(i, en, *refine(th, en, M)) for i, en, M in items]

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

    clip_num = clip_den = 0
    sr_time, sr_peak = 0.0, 0
    for k, p in enumerate(th_pages):
        th = th_feats[k].img
        th_l = cv2.LUT(th, lut)
        dbg = out / f"debug_{k:03d}.jpg" if a.debug else None
        full = None
        if k in prep:
            items = []
            for i, en, Wf, Ws, S, asc in prep[k]:
                en_sr = sr.upscale(en) if sr else None
                if sr:
                    sr_time += sr.last_time
                    sr_peak = max(sr_peak, sr.peak)
                    print(f"sr: page {i:03d} upscaled in {sr.last_time:.2f}s, peak {sr.peak / 2**20:.0f} MiB")
                items.append((en, en_sr, Wf, Ws, S, cv2.LUT(asc, lut)))
            res, en_all, en_valid, full, lstats, sregions, astats = transplant_page(
                th_l, items, dbg, local=not a.no_local_align,
                stray=not a.no_stray, page=k, art_text=not a.no_art_text)
            if lstats:
                shift = max(s for s, _, _ in lstats)
                ku, tt = sum(u for _, u, _ in lstats), sum(t for _, _, t in lstats)
                print(f"local align: page {k:03d}, max shift {shift:.1f} px, {ku}/{tt} tiles used")
            if sregions:
                print(f"sr regions: page {k:03d}, {sregions[0]} of {sregions[1]} use the model")
            results[k] = (en_all, en_valid)
            del items
            if sr:
                sr.free()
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
        residue = lens_residue(list(files))
        for f, boxes in residue.items():
            if boxes:
                k = files[f]
                print(f"page {k:03d}: patching {len(boxes)} leftover Thai line(s): "
                      + ", ".join(b["text"][:20] for b in boxes))
                img = cv2.imread(f)
                patch_residue(img, *results[k], boxes)
                cv2.imwrite(f, img)
        if a.verify:
            remaining, ignored = verify_pages(files)
            if remaining is None:
                print("verify: Lens pass failed, results unknown")
            else:
                pages = len({r["page"] for r in remaining})
                print(f"verify: {len(remaining)} Thai line(s) remain on {pages} page(s)")
                for r in remaining:
                    print(f'verify: page {r["page"]:03d}: "{r["text"]}" at '
                          f'{r["x"]},{r["y"]},{r["w"]},{r["h"]}')
                print(f"verify: ignored {ignored} tiny detection(s)")
    print(f"wrote {len(th_pages)} pages to {out}")
    if sr:
        print(f"sr: {sr.name} on {'cuda' if sr.cuda else 'cpu'}: {sr_time:.1f}s of upscaling "
              f"for {sum(len(v) for v in prep.values())} pages, peak {sr_peak / 2**20:.0f} MiB VRAM")


if __name__ == "__main__":
    main()
