#!/usr/bin/env python3
"""Transplant English lettering from a low-res MANGA Plus scan onto the high-res Thai scan.

Usage: transplant.py EN_CHAPTER_DIR TH_CHAPTER_DIR OUT_DIR [--debug] [--sr MODEL]
"""
import argparse
import difflib
import functools
import hashlib
from itertools import groupby
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # Also with python -P.
import native
import page_workers
import safe_cv  # noqa: F401

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
WORK_W = 900  # width used for feature matching

# Local alignment on top of the global affine. A panel the Thai edition re-composed sits a few px
# off the affine, so every edge in it differs and the whole panel gets masked. Estimate a per-tile
# translation at English resolution (the TH-small grid) and use it for the diff and the paste.
LOCAL_TILE = 128        # tile size, TH-small px
LOCAL_STEP = 64         # ~50% overlap between tiles
LOCAL_MIN_STD = 8.0     # nearly blank Thai tile: nothing to correlate
LOCAL_MIN_RESPONSE = 0.15
LOCAL_PROOF = 0.85      # likeness of the prints after a shift of more than LOCAL_FREE px
LOCAL_FREE = 3.0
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

    def __init__(self, name, *, cpu=False):
        try:
            import spandrel
            import torch
        except ImportError as e:
            raise SystemExit(f"--sr needs spandrel and torch: pip install --user spandrel  ({e})")
        import english_print
        english_print._enable_blocking_cuda_sync(torch)
        self.torch = torch
        self.path = model_path(name)
        desc = spandrel.ModelLoader().load_from_file(str(self.path))
        if desc.input_channels != 3 or desc.output_channels != 3:
            raise SystemExit(f"--sr: {self.path.name} is a {desc.input_channels}-channel model, "
                             f"this needs a 3-channel one")
        self.scale = int(desc.scale)
        self.cuda = not cpu and torch.cuda.is_available()
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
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

    def upscale_gray(self, img):
        """Return a grayscale image scaled by the model factor, skipping redundant BGR/RGB full-page copies."""
        if img.ndim != 2:
            return cv2.cvtColor(self.upscale(img), cv2.COLOR_BGR2GRAY)
        h, w = img.shape
        f = self.scale
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        out = np.empty((h * f, w * f), np.uint8)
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
                crop = o[oy:oy + (y1 - y0) * f, ox:ox + (x1 - x0) * f]
                out[y0 * f:y1 * f, x0 * f:x1 * f] = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        if self.cuda:
            torch.cuda.synchronize()
            self.peak = torch.cuda.max_memory_allocated()
        self.last_time = time.time() - t0
        return out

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
    cv2.setRNGSeed(0)  # Its search trees are drawn by lot. The same pages have to match the same way every time.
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
    # Matching a credit or a recurring logo alone cannot register a page.
    if not n:
        return None, 0
    extent = np.ptp(src[inl.ravel() != 0], axis=0)
    if np.any(extent < 0.18 * np.array(en.img.shape[1::-1])):
        return None, 0
    scale = np.hypot(M[0, 0], M[1, 0])
    if not (0.3 < scale < 10):
        return None, 0
    return M, n


def _spread_halves(feat):
    """Return (x offset, feature) pairs for an unusually wide side-by-side source spread."""
    h, w = feat.img.shape[:2]
    if w / max(h, 1) < 0.95:
        return ()
    cut = w // 2
    # Keep a narrow overlap so a gutter does not remove the first/last ink column.  The
    # returned x offset restores a half's transform to the full Thai spread.
    overlap = max(0, min(24, cut // 40))
    halves = []
    for x0, x1 in ((0, cut + overlap), (cut - overlap, w)):
        if x1 - x0 < h * 0.35:
            continue
        halves.append((x0, Feat(feat.img[:, x0:x1])))
    return tuple(halves)


def _page_slot(en, th, M):
    """Which part of the source does the registered English page cover?"""
    h, w = en.img.shape[:2]
    H, W = th.img.shape[:2]
    scale = np.hypot(M[0, 0], M[1, 0])
    x, y = M @ (w / 2, h / 2, 1)
    # Reject wrong crops, rotations and transforms outside the source.
    if (M[0, 0] <= 0 or abs(M[1, 0]) > 0.05 * scale or
            not 0.78 < h * scale / H < 1.25 or abs(y / H - 0.5) > 0.12):
        return None
    if W >= 0.95 * H and w < 0.95 * h:
        if 0.39 < w * scale / W < 0.63:
            if abs(x / W - 0.25) < 0.10:
                return "left"
            if abs(x / W - 0.75) < 0.10:
                return "right"
    elif 0.78 < w * scale / W < 1.25 and abs(x / W - 0.5) < 0.12:
        return "whole"
    return None


def _sparse_title(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return 0.001 < np.mean(gray < 238) < 0.025 and gray.std() > 3


def _split_source_match(en, sources, min_inliers):
    """Confirm both halves of a single English spread printed on two source pages."""
    if en.img.shape[1] < 0.95 * en.img.shape[0]:
        return None
    halves = [half for _, half in _spread_halves(en)]
    for order in (halves[::-1], halves):
        counts = []
        for half, source in zip(order, sources):
            M, n = match(half, source)
            if n < min_inliers or _page_slot(half, source, M) != "whole":
                break
            counts.append(n)
        if len(counts) == 2:
            return min(counts)
    return None


def pair_pages(en_feats, th_feats, min_inliers=40, pool=None):
    """Return (English index, source index, transform, inliers) in reading order.

    Only adjacent pages on opposite sides may share a source. An English
    spread printed separately gets a pair of source indices. It and sparse
    titles have no single usable transform and retain the English original.
    With a pool, the most likely matches of the next pages are made meanwhile.
    """
    pairs = []
    halves = {}
    start = 0
    likely = {}
    for i, ef in enumerate(en_feats):
        for n in range(4) if pool and pairs else ():
            pair = i + n, start + n
            if pair not in likely and pair[0] < len(en_feats) and pair[1] < len(th_feats):
                likely[pair] = pool.submit(match, en_feats[pair[0]], th_feats[pair[1]])
        best = (None, 0, None, None)
        # Try the expected page first, allowing for source-only inserts.
        h, w = ef.img.shape[:2]
        # Before the first anchor, both editions can have unrelated covers,
        # credits and adverts. Advance the search horizon with the donor so
        # four unmatchable inserts cannot hide the entire chapter.
        stop = start + 4 if start else i + 4
        for k in range(start, min(len(th_feats), stop)):
            tf = th_feats[k]
            H, W = tf.img.shape[:2]
            if W >= 0.95 * H and w < 0.95 * h:
                if k not in halves:
                    halves[k] = _spread_halves(tf)
                regions = halves[k]
            else:
                regions = ((0, tf),)
            for xoff, region in regions:
                M, n = likely[i, k].result() if region is tf and (i, k) in likely else match(ef, region)
                if M is None or n <= best[1]:
                    continue
                M = M.copy()
                M[0, 2] += xoff
                slot = _page_slot(ef, tf, M)
                if slot is not None and (len(regions) == 1 or slot == ("right" if xoff else "left")):
                    best = (M, n, k, slot)
            if best[1] >= max(100, min_inliers):
                break
        M, n, k, slot = best
        if k is None or n < (min_inliers if slot == "whole" else max(20, min_inliers - 20)):
            if pairs and pairs[-1][1] == start:
                start += 1  # A missed second half closes the previous spread.
            pairs.append((i, None, None, n))
            continue
        start = k + int(slot == "whole" or (i > 0 and pairs[-1][1] == k))
        pairs.append((i, k, M, n))

    # A weak half needs a strong partner at the same scale on the other side.
    # Never expose the untouched half of a partially matched source spread.
    for k, group in groupby(pairs, key=lambda pair: pair[1]):
        if k is None:
            continue
        entries = list(group)
        slots = {_page_slot(en_feats[i], th_feats[k], M) for i, _, M, _ in entries}
        if len(entries) == 1 and slots == {"whole"}:
            continue
        if len(entries) == 2 and slots == {"left", "right"}:
            (_, _, first, n), (_, _, second, m) = entries
            if abs(first[0, 0] / second[0, 0] - 1) < 0.06 and max(n, m) >= min_inliers:
                continue
        for i, _, _, n in entries:
            pairs[i] = (i, None, None, n)

    # Account for isolated gaps only when their neighbours bound the available
    # source pages. Never manufacture a transform or a feature count.
    for i, k, _, n in pairs:
        if k is not None:
            continue
        prev = pairs[i - 1][1] if i else -1
        following = pairs[i + 1][1] if i + 1 < len(pairs) else len(th_feats)
        if prev is None or following is None:
            continue
        if following == prev + 3:
            score = _split_source_match(en_feats[i], th_feats[prev + 1:following], min_inliers)
            if score is not None:
                pairs[i] = (i, (prev + 1, prev + 2), None, score)
        elif following == prev + 2:
            en, th = en_feats[i].img, th_feats[prev + 1].img
            if (_sparse_title(en) and _sparse_title(th) and
                    abs(en.shape[1] / en.shape[0] - th.shape[1] / th.shape[0]) < 0.08):
                pairs[i] = (i, prev + 1, None, n)
    return pairs


def output_plan(pairs, en_feats, th_feats, min_gain):
    """Yield (English indices, source index or None, copy reason) for each output PNG."""
    en_colour = {i for i, f in enumerate(en_feats) if is_coloured_page(f.img)}
    src_colour = {i for i, f in enumerate(th_feats) if is_coloured_page(f.img)}
    gains = [np.hypot(M[0, 0], M[1, 0]) for i, k, M, _ in pairs
             if M is not None and i not in en_colour and k not in src_colour]
    low_gain = bool(gains) and np.median(gains) < min_gain
    for k, group in groupby(pairs, key=lambda pair: pair[1]):
        entries = list(group)
        indices = [i for i, *_ in entries]
        reason = None
        if k is None:
            for i in indices:
                yield [i], None, "colour" if i in en_colour else "unmatched"
            continue
        sources = k if isinstance(k, tuple) else (k,)
        if src_colour.intersection(sources) or en_colour.intersection(indices):
            reason = "colour"
        elif len(sources) == 2:
            reason = "English spread"
        elif any(M is None for _, _, M, _ in entries):
            reason = "sparse title"
        elif low_gain or any(np.hypot(M[0, 0], M[1, 0]) < min_gain for _, _, M, _ in entries):
            reason = "low gain"
        if reason:
            for i in indices:
                yield [i], None, reason
        else:
            yield indices, k, None


# Alignment cache: page matching (SIFT, RANSAC) and ECC refinement give the same answer for the same pixels,
# so a re-render of a chapter (a fix check, a second batch pass) reuses them; about half of a render's time.
# MT_ALIGN_CACHE= (empty) turns it off.
ALIGN_CACHE = os.environ.get("MT_ALIGN_CACHE", str(Path.home() / ".cache" / "mangatransplant" / "align"))


def _align_key(tag, *parts):
    if not ALIGN_CACHE:
        return None
    h = hashlib.sha1(tag.encode())
    for x in parts:
        h.update(x.tobytes() if isinstance(x, np.ndarray) else str(x).encode())
        h.update(str(getattr(x, "shape", "")).encode())
    return h.hexdigest()


def _align_get(key):
    if key is None:
        return None
    try:
        return json.loads((Path(ALIGN_CACHE) / key[:2] / f"{key}.json").read_text())
    except (OSError, ValueError):
        return None


def _align_put(key, value):
    if key is None:
        return
    d = Path(ALIGN_CACHE) / key[:2]
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(value))
        tmp.replace(d / f"{key}.json")
    except OSError:
        pass


def refine(th, en, M):
    """ECC-refine the EN->TH transform at EN resolution.

    Returns (W_full, W_small, S): inverse maps TH full-res / TH small coords -> EN coords, and S = TH->small scale."""
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    S = 1.0 / scale
    a = cv2.resize(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY), None, fx=S, fy=S, interpolation=cv2.INTER_AREA)
    b = cv2.cvtColor(en, cv2.COLOR_BGR2GRAY)
    W = cv2.invertAffineTransform(np.float32(M) * np.float32(S)).astype(np.float32)
    key = _align_key("refine2", th, en, np.float32(M))
    hit = _align_get(key)
    if hit is not None:
        W = np.float32(hit["W"])
    else:
        try:
            _, W = native.align(cv2.GaussianBlur(a, (5, 5), 0).astype(np.float32),
                                        cv2.GaussianBlur(b, (5, 5), 0).astype(np.float32), W, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7), None, 5)
        except cv2.error:
            pass  # keep feature-based estimate
        _align_put(key, {"W": W.tolist()})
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


def _neighbours(g):
    """Stack the eight adjacent tiles. Outside the grid counts as unknown."""
    h, w = g.shape
    p = np.pad(g, 1, constant_values=np.nan)
    return np.stack([p[j:j + h, i:i + w] for j in range(3) for i in range(3)
                     if (j, i) != (1, 1)])


def _reject_isolated_shifts(dx, dy):
    """Don't let a false match on translated lettering spread through blank paper."""
    # Overlapping tiles should agree within a few pixels for a real panel shift.
    # Keep ambiguous edges and coherent offsets, even if the offset is large.
    distance = np.hypot(_neighbours(dx) - dx, _neighbours(dy) - dy)
    isolated = ((np.hypot(dx, dy) > 3) & (np.isfinite(distance).sum(axis=0) >= 2)
                & ~(distance <= 3).any(axis=0))
    dx[isolated] = dy[isolated] = np.nan


def _fill_unknown(*grids):
    """Propagate medians one ring at a time. An entirely unknown grid gets zero shift."""
    for g in grids:
        unknown = np.isnan(g)
        while unknown.any():
            neighbours = _neighbours(g)
            fill = unknown & np.isfinite(neighbours).any(axis=0)
            if not fill.any():
                g[unknown] = 0.0
                break
            g[fill] = np.nanmedian(neighbours[:, fill], axis=0)
            unknown[fill] = False
    return grids


def _proven_shift(tile, page, corner, shift):
    """A real offset lays print onto the same print.

    Two logos of different size, or two texts, also correlate somewhere. Following such a
    match bends the drawing around it.
    """
    h, w = tile.shape
    M = np.float32([[1, 0, corner[0] + shift[0]], [0, 1, corner[1] + shift[1]]])
    moved = cv2.warpAffine(page, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    still = page[corner[1]:corner[1] + h, corner[0]:corner[0] + w]
    if moved.std() < 1:
        return False
    after = np.corrcoef(tile.ravel(), moved.ravel())[0, 1]
    before = np.corrcoef(tile.ravel(), still.ravel())[0, 1] if still.std() >= 1 else 0
    return after >= LOCAL_PROOF and after > before


def local_shift_grid(a, b):
    """Per-tile translation that moves the warped English page onto the Thai page, TH-small px.

    a: Thai grayscale, b: English warped into Thai coordinates (both TH-small). Tiles are
    LOCAL_TILE px with ~50% overlap; a tile stays unknown when the Thai tile is nearly blank, its
    phase-correlation response is low, or the shift is too large or isolated. Unknown tiles are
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
            if np.hypot(sx, sy) > LOCAL_FREE and not _proven_shift(ta, gb, (x0, y0), (sx, sy)):
                continue
            dx[j, i], dy[j, i] = sx, sy
    _reject_isolated_shifts(dx, dy)
    used = int(np.isfinite(dx).sum())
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


def warp_exclusions(shape, rects, W, size, dx=None, dy=None):
    omitted = np.zeros(shape, np.uint8)
    # Include the resampling fringe around the excluded print (the end plate's white rim).
    pad = 4
    for x, y, w, h in rects:
        cv2.rectangle(omitted, (x - pad, y - pad), (x + w + pad - 1, y + h + pad - 1), 255, -1)
    omitted = cv2.warpAffine(omitted, W, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    if dx is not None:
        omitted = shift_remap(omitted, dx, dy)
    return omitted > 0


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
    shifts = ()
    if local:
        fdx, fdy, used, total, mx = local_field(a, b)
        b = shift_remap(b, fdx, fdy, value=255)
        valid = shift_remap(valid, fdx, fdy, interp=cv2.INTER_NEAREST)
        field = (fdx, fdy, used, total, mx)
        shifts = (fdx, fdy)
    if exclude:
        omitted = warp_exclusions(en.shape[:2], exclude, W, (w, h), *shifts)
        # Clear excluded differences before they grow into neighbouring art (OP 1197 p14).
        b[omitted] = a[omitted]
    da = cv2.GaussianBlur(a, (3, 3), 0).astype(np.int16)
    db = cv2.GaussianBlur(b, (3, 3), 0).astype(np.int16)
    diff = np.abs(da - db).astype(np.uint8)
    if exclude:
        diff[omitted] = 0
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
        for m_ in (keep, wm, swm):
            if m_ is not None:
                m_[omitted] = 0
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


EDGE_LINE_PAD = 4    # full-res px an English line keeps from the page border it would cross
EDGE_BLOCK_NEAR = 1.6  # line heights: a gap this small stacks two English lines in one block


def edge_blocks(words, Wf, size):
    """English text blocks the source page's border cuts, how far to slide each, and its area.

    The English scan is generally the wider of the two: the warp lines its art up with the source's,
    so its own page edge then falls outside the source page and lettering near that edge lands past
    the output's border, losing its first letters (Spy x Family 144 p10: "CHANGE", "CONTEXT",
    "RELATIONSHIPS." cut at the bottom left). A block is slid in whole so its lines keep the
    block's own layout, by the smallest amount that keeps every line EDGE_LINE_PAD px inside.
    Lines stack into a block only where they are one above the other: a caption's box slants across
    the column beside it (Sakamoto 284 p3) and must not drag that column's lines along.
    Returns [(dx, dy, [quad, ...], [other quad, ...], [index, ...]), ...]: the slide, its lines'
    quads, the quads of the page's other lines, and its lines' indices in `words`, full-res px.
    """
    H, W = size[1], size[0]
    if not words:
        return []
    F = cv2.invertAffineTransform(Wf)
    sc = float(np.sqrt(abs(np.linalg.det(F[:, :2]))))  # EN px -> full-res px
    boxed = []
    for w in words:
        c = (w["x"] + w["w"] / 2, w["y"] + w["h"] / 2)
        pts = cv2.boxPoints((c, (w["w"], w["h"]), float(np.degrees(w.get("r", 0)))))
        p = F @ np.c_[pts, np.ones(4)].T
        boxed.append((float(p[0].min()), float(p[1].min()), float(p[0].max()), float(p[1].max()),
                      w["h"] * sc, p.T))
    n = len(boxed)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        x0, y0, x1, y1, h = boxed[i][:5]
        for j in range(i):
            o0, p0, o1, p1, g = boxed[j][:5]
            overlap = min(x1, o1) - max(x0, o0)
            gap = max(y0, p0) - min(y1, p1)
            if overlap > 0.3 * max(1.0, min(x1 - x0, o1 - o0)) and \
                    max(h, g) < 1.5 * min(h, g) and \
                    -0.25 * min(h, g) < gap < EDGE_BLOCK_NEAR * max(h, g):
                parent[root(i)] = root(j)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)

    def near(q, r):
        a = cv2.contourArea(q.astype(np.float32))
        b = cv2.contourArea(r.astype(np.float32))
        inter = cv2.intersectConvexConvex(q.astype(np.float32), r.astype(np.float32))[0]
        return inter > 0.5 * max(1.0, a + b - inter)

    # a line Lens read twice, or a garbled second read on the same line, slides with it: two copies
    # of one line that land apart would print doubled
    blocks = [list(v) for v in groups.values()]
    merged = []
    while blocks:
        b = blocks.pop()
        grew = True
        while grew:
            grew = False
            for k in range(len(blocks) - 1, -1, -1):
                if any(near(boxed[i][5], boxed[j][5]) for i in b for j in blocks[k]):
                    b += blocks.pop(k)
                    grew = True
        merged.append(b)
    out = []
    for idx in merged:
        dx = max(max(0.0, EDGE_LINE_PAD - boxed[i][0]) - max(0.0, boxed[i][2] - (W - 1 - EDGE_LINE_PAD))
                 for i in idx)
        dy = max(max(0.0, EDGE_LINE_PAD - boxed[i][1]) - max(0.0, boxed[i][3] - (H - 1 - EDGE_LINE_PAD))
                 for i in idx)
        if max(abs(dx), abs(dy)) < 1.0:
            continue  # inside the pad already: nothing is cut
        # another line's letters (a balloon over the caption's band, Sakamoto 284 p3) are no part
        # of this block's slide
        out.append((dx, dy, [boxed[i][5] for i in idx],
                    [boxed[i][5] for i in range(n) if i not in set(idx)], idx))
    return out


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
CO_CHROMA = int(os.environ.get("CO_CHROMA", 40))     # channel spread that is coloured print, not a grey scan
CO_SHARE = float(os.environ.get("CO_SHARE", 0.05))   # share of a text block that has to be coloured
CO_RING = int(os.environ.get("CO_RING", 24))         # full-res px round a coloured block: where its tint is measured
CO_SAME = int(os.environ.get("CO_SAME", 40))         # per-channel gap from that tint still counting as its print
CO_INK = int(os.environ.get("CO_INK", 150))          # grey below which the source's own mark is a glyph, not print
CO_GLYPH = int(os.environ.get("CO_GLYPH", 8000))     # largest source mark (px) still a glyph: a rule runs on
CO_PAGE_SHARE = float(os.environ.get("CO_PAGE_SHARE", 0.001))  # coloured pixels for a full-page bypass


def coloured_page_fraction(img):
    """Fraction of a page carrying meaningful chroma, ignoring near-grey scan noise."""
    if img.ndim != 3 or img.shape[2] < 3:
        return 0.0
    b, g, r = cv2.split(img[:, :, :3])
    spread = cv2.max(cv2.max(b, g), r) - cv2.min(cv2.min(b, g), r)
    return float(np.mean(spread > CO_CHROMA))


def is_coloured_page(img):
    """Return true for a deliberately coloured page, rather than a grayscale page's JPEG drift."""
    if img.ndim != 3 or img.shape[2] < 3:
        return False
    # Include muted washes as well as small areas of saturated print.
    sample = img[::4, ::4, :3]
    return (coloured_page_fraction(img) >= CO_PAGE_SHARE or
            np.mean(np.ptp(sample, axis=2) > 15) >= 0.03)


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
    raw_t = cv2.cvtColor(th[sl], cv2.COLOR_BGR2GRAY)
    raw_e = cv2.cvtColor(en_c[sl], cv2.COLOR_BGR2GRAY)
    tg = cv2.GaussianBlur(raw_t.astype(np.float32), (0, 0), LA_SIGMA)
    eg = cv2.GaussianBlur(raw_e.astype(np.float32), (0, 0), LA_SIGMA)
    diff = ((np.abs(tg - eg) > LA_DIFF) & m[sl]).astype(np.uint8)
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    diff |= (english_only_ink(raw_t, raw_e) & m[sl]).astype(np.uint8)
    g = int(LA_GROW + LA_FEATHER)
    r = cv2.dilate(diff, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2))
    a = cv2.GaussianBlur(r.astype(np.float32), (0, 0), LA_FEATHER / 2)
    # never reach past the lettering mask, which itself has a soft edge
    a *= cv2.GaussianBlur(mask[sl], (0, 0), 1.5).astype(np.float32) / 255
    a[valid[sl] == 0] = 0
    out[sl] = a
    return out


def colour_letter_block(th, en_c, mask, valid):
    """Text blocks whose lettering sits on or is itself coloured print.

    The composite and the hole rebuild work in grey, so a colour logo or a colour ticker comes out
    as a grey ghost of the English letters with the source's scan lines through it (the Dandadan
    logo, Sakamoto's red "ÚLTIMAS NOTÍCIAS"). A grey scan's channels stay within a few levels of
    each other (100274_140 p3: a spread of 1 at most), so a spread well above that is coloured
    print: there the English edition's block is pasted whole in colour instead.
    """
    def spread(im):
        b, g, r = cv2.split(im)
        return cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))

    colour = cv2.max(spread(th), spread(en_c)) > CO_CHROMA
    colour = cv2.boxFilter(colour.astype(np.float32), -1, (5, 5)) > 0.2
    block = (mask > 127) & (valid > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(block.astype(np.uint8))
    share = np.bincount(lab[block & colour], minlength=n) / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
    keep = share >= CO_SHARE
    keep[0] = False
    return keep[lab] & block


def colour_block_paste(th, en_c, block, mask, valid, lettering=None):
    """The coloured block's English pixels, its flat fields taking the source print's own ink.

    The two presses print the same flat colour a few levels apart (the yellow credits band: 14 in
    red), so the English pixels alone leave a paler patch where the source's lettering was. The
    offset is measured per channel on a ring of flat coloured print round the block; the block's
    letters keep the English ink so they keep their hue. Where the source itself already shows
    that flat colour its own pixels are the print (the English page's paper is a few levels out,
    and its panel border's bright rim is not lettering): only the source's lettering takes the
    corrected English field (Sakamoto's yellow credits bands). `lettering`: the English page's
    own lettering, which is pasted whatever the source print shows under it.
    """
    out = en_c.copy()
    if not block.any():
        return out
    spread = lambda im: im.astype(np.int16).max(2) - im.astype(np.int16).min(2)
    grey = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = lambda im: np.abs(grey(im) - cv2.GaussianBlur(grey(im), (0, 0), 2))
    field = lambda im: (spread(im) > CO_CHROMA) & (detail(im) < 6)
    grow = lambda m_, r: cv2.dilate(m_.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
    ring = grow(block, CO_RING) & ~grow(block, 2) & (valid > 0) & ~(mask > 127) & field(th)
    if ring.sum() < 300:
        return out
    bias = np.median(th[ring].astype(np.float32) - en_c[ring].astype(np.float32), axis=0)
    tint = np.rint(np.median(th[ring].astype(np.float32), axis=0)).astype(np.uint8)[None, None]
    same = np.abs(th.astype(np.int16) - tint.astype(np.int16)).max(2) <= CO_SAME
    # (not the source's own lettering or its fringing: a ruled border runs on, a glyph does not)
    g = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
    n, glab, gst, _ = cv2.connectedComponentsWithStats((g < CO_INK).astype(np.uint8))
    glyph = (gst[:, cv2.CC_STAT_AREA] <= CO_GLYPH) & (gst[:, cv2.CC_STAT_WIDTH] <= 150) & \
            (gst[:, cv2.CC_STAT_HEIGHT] <= 150)
    glyph[0] = False
    same &= cv2.dilate(glyph[glab].astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    if lettering is not None:
        same &= ~lettering
    take = block & grow(field(en_c), 4) & ~same
    out[take] = np.clip(en_c[take].astype(np.float32) + bias, 0, 255).astype(np.uint8)
    keep = block & same
    out[keep] = th[keep]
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
SY_GLOW = int(os.environ.get("SY_GLOW", 90))  # full-res px round English letters searched for a soft glow
SY_GLOW_GAP = float(os.environ.get("SY_GLOW_GAP", -255))  # blurred grey the glow is lighter than the source print by
SY_GLOW_LIT = float(os.environ.get("SY_GLOW_LIT", 15))  # grey levels the English page must be lighter than the
#                                                         source by for the wide glow band; negative = off (old behaviour)
SY_GLOW_NEAR = int(os.environ.get("SY_GLOW_NEAR", 40))  # full-res px: narrow glow band kept everywhere
SY_GLOW_SRCPAPER = float(os.environ.get("SY_GLOW_SRCPAPER", 240))  # blurred source grey at or above which it is paper
SY_GLOW_EDARK = float(os.environ.get("SY_GLOW_EDARK", 140))  # blurred English grey at or below which it is no glow
SY_OUTLINE = int(os.environ.get("SY_OUTLINE", 2))  # full-res px of outline kept round English letters
SY_GROW = int(os.environ.get("SY_GROW", 6))  # full-res px: hole reaches this far past differing source pixels
SY_EDGE = int(os.environ.get("SY_EDGE", 9))  # full-res px beside a solid black shape whose screen the rebuild copies from the print
SY_SIGMA = float(os.environ.get("SY_SIGMA", 2.0))    # full-res px: blur that turns dots into tone for the English guide


SY_LOCK = os.environ.get("SY_LOCK", "1") == "1"  # lattice-locked rebuild of regular dot screens
SY_LOCK_TOL = float(os.environ.get("SY_LOCK_TOL", 0.3))  # px a donor offset may miss a lattice vector by
SY_PHASE_PATCH = os.environ.get("SY_PHASE_PATCH", "1") == "1"  # fitted screen also replaces copied squares round text
SY_BLANK = os.environ.get("SY_BLANK", "1") == "1"  # fit a source dot screen under blank English paper
SY_BLANK_R = int(os.environ.get("SY_BLANK_R", 30))  # full-res px from the nearest English letter
SY_RESTYLE = os.environ.get("SY_RESTYLE", "1") == "1"  # redraw text on dot screens: English ink, even outline, fitted screen
SY_RING = int(os.environ.get("SY_RING", 5))  # full-res px of the white outline drawn round English letters on a screen
SY_LOCK_GUARD = float(os.environ.get("SY_LOCK_GUARD", 30))  # blurred grey gap to the English art where the
#                                                           # locked fill gives way to the plain rebuild
SL_R = 24  # px: longest screen period looked for
# a row of light marks that repeats along the print (rivets on a beam, KB 140 p1): one mark is the
# unit a lattice fill cannot see (a single row is no 2-D screen), so each mark the rebuild covers is
# copied from the print's own intact marks on the same row
RW_ON = os.environ.get("RW_ON", "1") == "1"  # rebuild rows of marks from their intact neighbours
RW_MARK = float(os.environ.get("RW_MARK", 150))  # grey above which a print mark counts as one
RW_MARK_W = (3, 18)    # full-res px: a mark's blob width
RW_MARK_H = (4, 14)    # ... and height
RW_MARK_AREA = (10, 400)  # ... and area
RW_MIN = int(os.environ.get("RW_MIN", 8))  # marks the English page needs on a row before it is used
RW_STEP = (6, 24)      # full-res px: spacing of the marks along their row
RW_STEP_SPREAD = 0.4   # a mark may sit this share of the spacing off the row's step
RW_SLOPE = 0.15        # steepest row accepted, in px down per px across
RW_LINE_TOL = float(os.environ.get("RW_LINE_TOL", 2.0))  # px a mark may sit off its row's line
# guided inpainting network (ginp.py) that fills holes from the English page's shapes and the print
# round the hole; "" turns it off. It ranks above the dot-grid lock and the patch rebuild on the
# held-out benchmark, so it fills first and they only get the holes it fails the checks on
SY_MODEL = os.environ.get("SY_MODEL", str(Path(__file__).resolve().parent / "models" / "ginp.pt"))
SY_MODEL_KEEP = os.environ.get("SY_MODEL_KEEP", "1") == "1"  # the model also takes line art / solid areas
SY_MODEL_TILE = int(os.environ.get("SY_MODEL_TILE", 512))  # px: largest core one model call fills
SY_MODEL_TONE = float(os.environ.get("SY_MODEL_TONE", 3))  # full-res px blur of the model's tone correction
SY_MODEL_RING = float(os.environ.get("SY_MODEL_RING", 24))
# the same ring offset for the English paste where no fill passed (0 = off)
SY_EN_RING = float(os.environ.get("SY_EN_RING", 24))  # blur (px) spreading the print-vs-English offset round a hole into it; 0 = off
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


SL_HARMONICS = np.array([(i, j) for i in range(3) for j in range(-2, 3)
                      if i > 0 or j > 0], dtype=np.float64)


def _screen_frequencies(lat, pos, residual):
    """Refine FFT-bin centres against the undamaged source samples."""
    frequencies = np.linalg.inv(np.column_stack(lat))
    offsets = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    use_native = native.library() is not None
    for i, f in enumerate(frequencies):
        for step in (1 / 2048, 1 / 8192, 1 / 32768):
            if use_native:
                best = native.screen_freq_best(pos, residual, f[0], f[1], step)
                f = f + step * offsets[best]
            else:
                trials = f + step * offsets
                power = np.abs(residual @ np.exp(2j * np.pi * (pos @ trials.T)))
                f = trials[power.argmax()]
        frequencies[i] = f
    return frequencies


def _screen_design(pos, frequencies):
    phase = 2 * np.pi * (pos @ (SL_HARMONICS @ frequencies).T)
    trend = np.column_stack((np.ones(len(pos)), pos / 100))
    return np.column_stack((trend, np.cos(phase), np.sin(phase)))


def _fit_screen(src, hi, ring, debug):
    lat = screen_lattice(hi, ring)
    if lat is None:
        if debug:
            print(f'{debug} no lattice', flush=True)
        return None
    pos = np.column_stack(np.nonzero(ring)).astype(np.float64)
    center = pos.mean(axis=0)
    pos -= center
    values = src[ring]
    freq = _screen_frequencies(lat, pos, hi[ring])
    design = _screen_design(pos, freq)
    # Hold out spatial blocks so phase drift and lookalike hatching cannot validate against
    # almost identical neighbouring samples.
    check = ((np.floor(pos[:, 0] / 16) + np.floor(pos[:, 1] / 16)) % 4 == 0)
    if check.sum() < 120 or (~check).sum() < 500:
        return None
    coeff = np.linalg.lstsq(design[~check], values[~check], rcond=None)[0]
    noise = values[check] - design[check, :3] @ coeff[:3]
    error = values[check] - design[check] @ coeff
    rms = np.sqrt(np.mean(noise ** 2))
    fit = 1 - np.mean(error ** 2) / max(1, rms ** 2)
    if debug:
        print(f'{debug} fit={fit:.3f} rms={rms:.1f} rate={freq.tolist()}', flush=True)
    if fit < .80 or rms < 16:
        return None
    return center, freq, np.linalg.lstsq(design, values, rcond=None)[0]


def _extend_screen_support(src, ring, labels, parts, anchor, fitted):
    """Add separate print samples only when they agree with the fitted phase."""
    center, freq, coeff = fitted
    yy, xx = np.nonzero(ring & (labels != anchor))
    design = _screen_design(np.column_stack((yy, xx)) - center, freq)
    values = src[yy, xx]
    noise = values - design[:, :3] @ coeff[:3]
    error = values - design @ coeff
    ids = labels[yy, xx]
    total = len(parts)
    energy = np.bincount(ids, weights=noise ** 2, minlength=total)
    residual = np.bincount(ids, weights=error ** 2, minlength=total)
    counts = parts[:, cv2.CC_STAT_AREA]
    agrees = (counts >= 150) & (energy >= 16 ** 2 * counts) & (residual <= 0.2 * energy)
    agrees[0] = False
    agrees[anchor] = True
    return agrees[labels]


def phase_screens(tg, eg, target, avoid, blank=False, *, radius=56):
    """Fit a local dot cell and tonal gradient. For blank paper, use English tone only in the ring."""
    dbg = os.environ.get("MT_LOCKDBG")
    out = tg.copy()
    used = np.zeros_like(target)
    _, groups, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(target.astype(np.uint8), np.ones((17, 17), np.uint8)))
    for c, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if w > 384 or h > 384:
            continue
        pad = radius + 8
        y0, x0 = max(0, y-pad), max(0, x-pad)
        sl = np.s_[y0:y+h+pad, x0:x+w+pad]
        wanted = target[sl] & (groups[sl] == c)
        if wanted.sum() < 50:
            continue
        src = tg[sl]
        srcl = cv2.GaussianBlur(src, (0, 0), 2.5)
        en = cv2.GaussianBlur(eg[sl], (0, 0), 3)
        gap = cv2.distanceTransform((~wanted).astype(np.uint8), cv2.DIST_L2, 5)
        clean = cv2.erode((~avoid[sl]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        # Both editions must show a plausible midtone. Keep the far side of nearby rock or
        # ink edges out of the calibration ring and let the English guide locate the edges.
        ring = clean & (gap <= radius) & (srcl > 100) & (srcl < 245) & (en > 100) & (en < 250)
        ring &= np.abs(cv2.Laplacian(srcl, cv2.CV_32F)) < 4
        if ring.sum() < 1500:
            if dbg:
                print(f'phase: {x},{y} target={wanted.sum()} ring={ring.sum()} insufficient support', flush=True)
            continue
        rl = ring & (np.abs(srcl - np.median(srcl[ring])) < 22)
        if rl.sum() < 1500:
            if dbg:
                print(f'phase: {x},{y} target={wanted.sum()} ring={rl.sum()} insufficient same-tone support', flush=True)
            continue
        hi = src - srcl
        samples = rl.sum()
        debug = f'phase: {x},{y} target={wanted.sum()} ring={samples}' if dbg else None
        fitted = _fit_screen(src, hi, rl, debug)
        if fitted is None and blank:
            # The ring can straddle a panel edge or a contour (KB 140 p5). Test contiguous
            # same-tone print separately, with the same held-out fit threshold.
            _, labels, parts, _ = cv2.connectedComponentsWithStats(rl.astype(np.uint8))
            for part in np.argsort(-parts[1:, cv2.CC_STAT_AREA]) + 1:
                size = parts[part, cv2.CC_STAT_AREA]
                if size < 1500 or size == samples:
                    break
                local_ring = labels == part
                debug = f'phase: {x},{y} target={wanted.sum()} local ring={size}' if dbg else None
                fitted = _fit_screen(src, hi, local_ring, debug)
                if fitted is not None:
                    support_ring = _extend_screen_support(src, rl, labels, parts, part, fitted)
                    rl = local_ring
                    break
        else:
            support_ring = rl
        if fitted is None:
            continue
        center, freq, coeff = fitted

        # The continuation of the source tone has to agree with the English shapes, after
        # measuring the print offset. This leaves crossing art to the normal tiers.
        yy, xx = np.nonzero(wanted)
        q = np.column_stack((yy, xx)) - center
        design = _screen_design(q, freq)
        tone = design[:, :3] @ coeff[:3]
        tone_ok = np.abs(tone - np.median(srcl[rl])) < 24
        if blank:
            support = cv2.distanceTransform((~support_ring).astype(np.uint8), cv2.DIST_L2, 5)
            tone_ok &= support[yy, xx] <= 64
        else:
            ring_bias = np.median(srcl[rl] - en[rl])
            tone_ok &= np.abs(tone - (en[yy, xx] + ring_bias)) < 34
        if tone_ok.sum() < 50:
            continue
        pred = design @ coeff
        out[sl][yy[tone_ok], xx[tone_ok]] = np.rint(pred[tone_ok]).clip(0, 255)
        used[sl][yy[tone_ok], xx[tone_ok]] = True
        if dbg:
            print(f'phase: {x},{y} rebuilt={tone_ok.sum()} of {wanted.sum()}', flush=True)
    return out, used


def fill_patches(th, tg, eg, hole, forbid, lat=None, allow=None, occluded=None):
    """Fill `hole` of the source page th (BGR; tg its grey as float) square by square with the
    nearby source square that best continues the pixels already there and whose blurred tone best
    matches the English page eg (grey float) at that spot. Squares touching `forbid` or the hole
    are never copied. With `lat` = (a, b), a screen's lattice vectors, a donor square must sit
    within SY_LOCK_TOL px of a lattice vector from the square it fills, so every copied dot lands
    in phase; with `allow`, donors come only from those pixels. Returns (filled image, mask of
    the hole pixels actually filled). Occluded pixels cannot guide patch continuity."""
    H, W = hole.shape
    out = th.copy()
    tl = cv2.GaussianBlur(tg, (0, 0), SY_SIGMA)
    gl = cv2.GaussianBlur(eg, (0, 0), SY_SIGMA)
    bad = forbid | hole
    if allow is not None:
        bad = bad | ~allow
    # Donor exclusions never change while the hole is filled. Calculate
    # admissible top-left corners once, before either template search.
    blocked = cv2.dilate(bad.astype(np.uint8), np.ones((SY_PATCH, SY_PATCH), np.uint8),
                         anchor=(0, 0)) != 0
    om = lattice_offsets(np.asarray(lat[0]), np.asarray(lat[1]), SY_SEARCH + SY_PATCH, SY_LOCK_TOL) \
        if lat is not None else None
    known = ~hole if occluded is None else ~(hole | occluded)
    tk = cv2.GaussianBlur(tg, (0, 0), 1.0)  # continuity on lightly blurred pixels: lines, not single dots
    cur = tk.copy()
    P, B, R = SY_PATCH, SY_STEP, SY_SEARCH
    fast = native.library() and tk.dtype == tl.dtype == gl.dtype == np.float32
    int_tk = cv2.integral(tk) if fast else None
    int_tl = cv2.integral(tl) if fast else None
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
                eligible = ~blocked[sy0:sy1-P+1, sx0:sx1-P+1]
                if om is not None:
                    oy0, ox0 = sy0 - by + R + P, sx0 - bx + R + P
                    eligible &= om[oy0:oy0 + eligible.shape[0], ox0:ox0 + eligible.shape[1]]
                if not eligible.any():
                    continue
                kn = known[win].astype(np.float32)
                ho = hole[win].astype(np.float32)
                if fast:
                    seen = kn.sum()
                    found = native.best_patch(
                        (tk[sy0:sy1, sx0:sx1], cur[win], kn / seen if seen >= 8 else np.zeros_like(kn)),
                        (tl[sy0:sy1, sx0:sx1], gl[win], SY_GUIDE * ho / max(ho.sum(), 1)), eligible,
                        integral=(int_tk[sy0:sy1 + 1, sx0:sx1 + 1], int_tl[sy0:sy1 + 1, sx0:sx1 + 1]))
                    if found is None:
                        continue
                    cy, cx = found[:2]
                else:
                    cost = np.zeros((sy1 - sy0 - P + 1, sx1 - sx0 - P + 1), np.float32)
                    if kn.sum() >= 8:
                        cost += cv2.matchTemplate(tk[sy0:sy1, sx0:sx1], cur[win], cv2.TM_SQDIFF, mask=kn) / kn.sum()
                    cost += SY_GUIDE * cv2.matchTemplate(tl[sy0:sy1, sx0:sx1], gl[win], cv2.TM_SQDIFF, mask=ho) / max(ho.sum(), 1)
                    cost[~eligible] = np.inf
                    if not np.isfinite(cost).any():
                        continue
                    cy, cx = np.unravel_index(int(np.argmin(cost)), cost.shape)
                src = np.s_[sy0 + cy:sy0 + cy + P, sx0 + cx:sx0 + cx + P]
                out[win][todo] = th[src][todo]
                cur[win][todo] = tk[src][todo]
                known[win] |= todo
    return out, known & hole


def row_marks(gray, valid):
    """[(x, y, w, h)]: the compact light marks in gray over valid, a row of specks on its print."""
    b = ((gray > RW_MARK) & valid).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
    return [(cen[i][0], cen[i][1], st[i, 2], st[i, 3]) for i in range(1, n)
            if RW_MARK_AREA[0] <= st[i, 4] <= RW_MARK_AREA[1]
            and RW_MARK_W[0] <= st[i, 2] <= RW_MARK_W[1]
            and RW_MARK_H[0] <= st[i, 3] <= RW_MARK_H[1]]


def row_line(marks):
    """(slope, intercept, marks): the straight row an evenly spaced group of marks makes, or None.
    A row is the line most marks share (a beam's specks), not the scatter of a print."""
    if len(marks) < RW_MIN:
        return None
    xy = np.array([(m[0], m[1]) for m in marks], np.float64)
    best = None
    found = native.row_line_best(xy[:, 0], xy[:, 1], 40 * RW_STEP[0], RW_SLOPE, RW_LINE_TOL)
    if found is not None:
        cnt, bi, bj = found
        a = (xy[bj, 1] - xy[bi, 1]) / (xy[bj, 0] - xy[bi, 0])
        b = xy[bi, 1] - a * xy[bi, 0]
        inl = np.abs(xy[:, 1] - (a * xy[:, 0] + b)) <= RW_LINE_TOL
        best = (cnt, a, b, inl)
    elif native.library() is None:
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                dx = xy[j, 0] - xy[i, 0]
                if abs(dx) < 40 * RW_STEP[0]:
                    continue
                a = (xy[j, 1] - xy[i, 1]) / dx
                if abs(a) > RW_SLOPE:  # a row of marks lies across the print, not down a panel edge
                    continue
                b = xy[i, 1] - a * xy[i, 0]
                inl = np.abs(xy[:, 1] - (a * xy[:, 0] + b)) <= RW_LINE_TOL
                if best is None or inl.sum() > best[0]:
                    best = (int(inl.sum()), a, b, inl)
    if best is None or best[0] < RW_MIN:
        return None
    sel = [marks[i] for i in np.nonzero(best[3])[0]]
    x = np.array([m[0] for m in sel])
    y = np.array([m[1] for m in sel])
    A = np.column_stack((x, np.ones(len(x))))
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    if np.sqrt(np.mean((A @ np.array([a, b]) - y) ** 2)) > RW_LINE_TOL:
        return None
    d = np.diff(np.sort(x))
    step = float(np.median(d))
    if not RW_STEP[0] <= step <= RW_STEP[1]:
        return None
    # a row of marks is evenly spaced: hatching or a print's speckle makes no regular step
    if (np.abs(d - step) <= RW_STEP_SPREAD * step).mean() < 0.6:
        return None
    # and it is one run of marks: a lone mark far down the same line is other art
    order = np.argsort(x)
    sel = [sel[i] for i in order]
    runs, start = [], 0
    for i, gap in enumerate(np.diff(np.sort(x))):
        if gap > 4 * step:
            runs.append(sel[start:i + 1])
            start = i + 1
    runs.append(sel[start:])
    sel = max(runs, key=len)
    if len(sel) < RW_MIN:
        return None
    return float(a), float(b), sel


def lock_marks(out, source, tg, eg, alpha, rebuilt, clean, pad=220):
    """Rebuild the marks of a row that repeats along the print (rivets on a beam, KB 140 p1) where
    the rebuild covers them. One row is no 2-D screen (its lattice has a single vector), so the
    patch fill copies marks at the wrong phase and breaks them into speckle. Both editions show the
    row: the English page, whose lettering left it intact, gives each mark's position, and every
    covered mark is copied from the print's own intact marks on the same row (`clean`), so the row
    keeps its own spacing and dot shape. Returns the image and the pixels written."""
    H, W = alpha.shape
    used = np.zeros((H, W), bool)
    ys, xs = np.nonzero(rebuilt)
    if not len(ys):
        return out, used
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad)
    sl = np.s_[y0:y1, x0:x1]
    row = row_line(row_marks(eg[sl], np.ones(rebuilt[sl].shape, bool)))
    if row is None:
        return out, used
    slope, line, marks = row
    src = [(m[0], m[1]) for m in row_marks(tg[sl], clean[sl] & ~rebuilt[sl])
           if abs(m[1] - (slope * m[0] + line)) <= RW_LINE_TOL]
    if len(src) < 3:  # the row has to be the print's own art too, not just the English page's
        return out, used
    src = np.array(src)
    if os.environ.get("MT_LOCKDBG"):
        print(f"marks: row slope {slope:.3f} at {line:.1f}, {len(marks)} english marks, "
              f"{len(src)} print marks at x {src[:, 0].min():.0f}..{src[:, 0].max():.0f}", flush=True)
    o, s, r, c = out[sl], source[sl], rebuilt[sl], clean[sl]
    h, w = r.shape
    # Every mark the English page shows is the print's own mark, softened: the target's place in
    # its period comes from the English mark beside it, and the same place in the print's mark
    # gives the pixels, so a dot keeps its own shape and the row its rhythm.
    src = src[np.argsort(src[:, 0])]
    step = float(np.median(np.diff(src[:, 0])))         # the print's spacing, a little tighter
    en_x = np.array(sorted(m[0] for m in marks))
    en_step = float(np.median(np.diff(en_x)))
    # The print's mark is taller than the softened English one: the strip reaches past it, so the
    # band, its dots and the beam round them all come from one place instead of three editions.
    half = max(5, int(np.ceil(max(m[3] for m in marks) / 2)) + 3)
    paste = alpha[sl] > 0.05
    for x in range(max(0, int(en_x[0] - en_step)), min(w, int(en_x[-1] + en_step) + 1)):
        u = (x - en_x[int(np.argmin(np.abs(en_x - x)))]) / en_step  # the target's place in a period
        sx, sy = src[int(np.argmin(np.abs(src[:, 0] - x)))]
        xs_ = int(round(sx + u * step))
        if not 0 <= xs_ < w:
            continue
        yc = int(round(slope * x + line))
        for y in range(yc - half, yc + half + 1):
            if not (0 <= y < h and paste[y, x]):
                continue
            ys_ = int(round(sy + y - (slope * x + line)))
            if 0 <= ys_ < h and c[ys_, xs_]:
                o[y, x] = s[ys_, xs_]
                used[y0 + y, x0 + x] = True
    return out, used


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
DN_LAID = 0.85  # correlation at a quarter of the size from which a page surely shows the same drawing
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
        self.measured = False
        self._measuring = False

    def measure(self, pages):
        """Judge every edition by two pages from the middle, before pages are done in any order.

        Its sharpness decides whether it is used on other pages. Judged by whatever a worker did
        before, a page would come out differently each time. pages holds pairs of a grey
        source page and its index.
        """
        usual = sorted(g.size for g, _ in pages)[len(pages) // 2] if pages else 0
        pages = [p for p in pages if p[0].size < 1.5 * usual]
        middle = len(pages) // 2
        self._measuring = True
        try:
            for grey, k in pages[max(0, middle - 1):middle + 1]:
                self.for_page(grey, k)
        finally:
            self._measuring = False
        self.measured = True

    def _feat(self, p):
        if p not in self.feat:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            self.feat[p] = self.sift.detectAndCompute(small, None)
        return self.feat[p]

    def laid(self, src_g, pages, i, src_small):
        """The page of the same number, if it plainly shows the same drawing at about the same place.

        Editions share their master, so this seldom fails, and saves the search for features.
        """
        don = cv2.imread(str(pages[i]), cv2.IMREAD_GRAYSCALE)
        small = lambda a: cv2.GaussianBlur(cv2.resize(a, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), 2)
        if don is None or abs(don.shape[1] / don.shape[0] - src_g.shape[1] / src_g.shape[0]) > 0.06:
            return None
        if not src_small:
            src_small.append(small(src_g))
        scale = np.diag([don.shape[1] / src_g.shape[1], don.shape[0] / src_g.shape[0], 1])
        try:
            score, warp = native.align(src_small[0], small(don), scale.astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6), None, 1)
        except cv2.error:
            return None
        if score < DN_LAID:
            return None
        up = np.array([[4, 0, 1.5], [0, 4, 1.5], [0, 0, 1]])  # Centres of the small pixels on the page.
        return pages[i], np.linalg.inv(up @ warp @ np.linalg.inv(up)), 10**6

    def for_page(self, src_g, k):
        import other_editions
        H, W = src_g.shape
        src_small = []
        lock, sift_src = threading.Lock(), []
        src_shared = {}

        def shared(name, fn):
            val = src_shared.get(name)
            if val is None:
                with lock:
                    val = src_shared.get(name)
                    if val is None:
                        val = fn()
                        src_shared[name] = val
            return val

        def src_feat():  # the source page's features, computed once and only on a cache miss
            with lock:
                if not sift_src:
                    sift_src.append(self.sift.detectAndCompute(
                        cv2.resize(src_g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), None))
            return sift_src[0]

        src_key = hashlib.sha1(src_g.tobytes()).hexdigest()

        def one(e):
            pages, sh = self.eds[e], self.sharp[e]
            sharp_eds = sum(len(x) >= 2 and max(x) >= DN_SHARP - 0.03 for x in self.sharp)
            if len(sh) >= 2 and max(sh) < DN_SHARP - 0.03 and sharp_eds >= DN_SHARP_EDS_MIN:
                # a softer print than the source is only a voter (see donor_usable); with three
                # sharp editions those vote among themselves, so it is not aligned at all
                return None
            near = sorted(range(len(pages)), key=lambda i: abs(i - k))[:6]
            key = _align_key("donor3", src_key, *[f"{pages[i]}:{os.path.getsize(pages[i])}" for i in near])
            hit = _align_get(key)
            if hit is not None:
                if hit.get("none"):
                    return None
                best = (Path(hit["page"]), np.float64(hit["H"]))
                warp = np.float32(hit["warp"]) if hit["warp"] is not None else None
            else:
                best = self.laid(src_g, pages, near[0], src_small)
                ks, ds = (None, None) if best else src_feat()
                if best is None and ds is None:
                    return None
                bf = cv2.BFMatcher()
                for i in near if best is None else ():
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
                    _align_put(key, {"none": True})
                    return None
                warp = "todo"
            don = cv2.imread(str(best[0]), cv2.IMREAD_GRAYSCALE)
            w = cv2.warpPerspective(don, best[1], (W, H), flags=cv2.INTER_CUBIC, borderValue=0)
            valid = cv2.warpPerspective(np.ones_like(don), best[1], (W, H), flags=cv2.INTER_NEAREST) > 0
            if isinstance(warp, str):
                try:
                    warp = np.eye(3, dtype=np.float32)
                    # Soft editions as well: laid on at half resolution they once gave torn hatching.
                    src_b2 = shared("b2", lambda: cv2.GaussianBlur(src_g, (0, 0), 2).astype(np.float32))
                    _, warp = native.align(src_b2,
                                                   cv2.GaussianBlur(w, (0, 0), 2).astype(np.float32), warp,
                                                   cv2.MOTION_HOMOGRAPHY,
                                                   (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-7),
                                                   valid.astype(np.uint8), 5)
                except cv2.error:
                    warp = None
                _align_put(key, {"page": str(best[0]), "H": np.asarray(best[1]).tolist(),
                                 "warp": None if warp is None else np.asarray(warp).tolist()})
            if warp is not None:
                w = cv2.warpPerspective(w, warp, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0)
                valid = cv2.warpPerspective(valid.astype(np.uint8), warp, (W, H),
                                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            # (the sharpness measure is as deterministic as the alignment: cached with it)
            q = hit.get("q") if hit is not None else None
            if q is None:
                src_f32 = shared("f32", lambda: src_g.astype(np.float32))
                q = donor_quality(donor_tone(w, src_f32, valid), src_f32, valid)[0]
                cur = _align_get(key)
                if cur is not None and not cur.get("none"):
                    cur["q"] = float(q)
                    _align_put(key, cur)
            if q > 0 and not self.measured:
                sh.append(q)
            if self._measuring:
                return None
            src_s15 = shared("s15", lambda: cv2.GaussianBlur(src_g.astype("f"), (0, 0), 1.5))
            src_sm15 = shared("sm15", lambda: cv2.resize(src_s15, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
            src_flt = shared("flat", lambda: other_editions.flat_tone(src_g))
            src_s3 = shared("s3", lambda: cv2.GaussianBlur(src_g.astype("f"), (0, 0), 3))
            return other_editions.as_print(w, valid, src_g,
                                           source_soft15=src_s15, source_small15=src_sm15,
                                           source_flat=src_flt, source_soft3=src_s3)

        # editions in parallel threads: SIFT matching and ECC release the GIL (each page's
        # features are cached per path, so threads never race on the same entry's creation result)
        with ThreadPoolExecutor(max_workers=max(1, min(4, len(self.eds)))) as ex:
            return [r for r in ex.map(one, range(len(self.eds))) if r is not None]


def donor_tone(don, tg, mask):
    """Donor greys mapped onto the source's by a monotone curve fitted on shared art."""
    if mask.sum() < 1000:
        return don
    qs = np.linspace(1, 99, 16)
    a = np.maximum.accumulate(percentiles(don[mask], qs) + np.arange(16) * 1e-3)
    b = percentiles(tg[mask], qs)
    if don.dtype == np.uint8:
        mapped = np.interp(np.arange(256, dtype=np.float32), a, b).clip(0, 255).astype(np.uint8)
        return cv2.LUT(don, mapped)
    # Integer-valued float arrays (e.g. raw uint8 donor slices cast to float32) map identically via a 256-entry LUT.
    don_u8 = don.astype(np.uint8)
    if np.array_equal(don_u8, don):
        mapped = np.interp(np.arange(256, dtype=np.float32), a, b).clip(0, 255).astype(np.uint8)
        return cv2.LUT(don_u8, mapped)
    return np.interp(don.astype(np.float32), a, b).clip(0, 255).astype(np.uint8)


def percentiles(values, q):
    """np.percentile, by counting where there are only 256 different values."""
    small = values if values.dtype == np.uint8 else values.astype(np.uint8)
    if values.dtype != np.uint8 and not np.array_equal(small, values):
        return np.percentile(values, q)
    up_to = np.cumsum(np.bincount(small.ravel(), minlength=256))
    place = np.asarray(q, np.float64) / 100 * (up_to[-1] - 1)
    low = np.floor(place)
    first, second = (np.searchsorted(up_to, p, side="right") for p in (low, np.minimum(low + 1, up_to[-1] - 1)))
    return first + (place - low) * (second - first)


def donor_quality(don, tg, mask):
    """(sharpness ratio, fine-detail correlation) of a donor against the source on shared art:
    about (1, 0.95) for the same print at the same resolution."""
    a, b = don.astype(np.float32), tg.astype(np.float32)
    soft_a, soft_b = cv2.GaussianBlur(a, (0, 0), 2), cv2.GaussianBlur(b, (0, 0), 2)
    same = mask & (cv2.absdiff(soft_a, soft_b) < 15)
    if np.count_nonzero(same) < 5000:
        return 0.0, 0.0
    ha, hb = a - soft_a, b - soft_b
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
        import english_print
        english_print._enable_blocking_cuda_sync(torch)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        ck = torch.load(SY_MODEL, map_location=dev, weights_only=True)
        if ck["cfg"].get("arch") == "lama":
            # pretrained manga LaMa with an English channel (lamag.py: next to the model's folder,
            # or in the repo)
            sys.path.insert(0, str(Path(SY_MODEL).resolve().parent.parent))
            from lamag import LamaG
            G = LamaG(pretrained=False).to(dev).eval()
        else:
            G = GInp(**ck["cfg"]).to(dev).eval()
        G.load_state_dict(ck["sd"])
        _GINP[SY_MODEL] = (torch, G, dev)
    return _GINP[SY_MODEL]


def inpainting():
    """Whether there is a guided inpainter."""
    return page_workers.ask("inpainting") if page_workers.asking() else ginp_model() is not None


def inpaint(eg, tg, hole):
    """One crop of the source page as the guided inpainter draws it."""
    if page_workers.asking():
        return page_workers.ask("inpaint", eg, tg, hole)
    torch, G, dev = ginp_model()
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)[None, None]
    with torch.no_grad():
        return G(t(eg) / 255, t(tg) / 255, t(hole))[0, 0].float().cpu().numpy() * 255


def model_fill(tg, eg, hole, pad=SY_MODEL_PAD):
    """Grey source page with `hole` filled by the guided inpainter, one crop per group of holes;
    None without the model."""
    if not inpainting():
        return None
    out = tg.copy()
    H, W = hole.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(hole.astype(np.uint8), np.ones((49, 49), np.uint8)))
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
                p = inpaint(eg[sl], tg[sl], hm)
                # the network's grey level drifts a little: move its low frequencies onto the
                # English page's (blurred offset spread over the hole only); fine detail stays its own
                hf = hm.astype(np.float32)
                tgt = eg[sl]
                if SY_MODEL_RING:
                    # the English page's upscaled screentone averages lighter than the print: its
                    # offset from the print, measured in the untouched print round the hole and
                    # spread into it, is added to the target (fills came out ~16 grey levels light)
                    hm8 = hm.astype(np.uint8)
                    rf = ((cv2.dilate(hm8, np.ones((41, 41), np.uint8)) > 0)
                          & ~(cv2.dilate(hm8, np.ones((9, 9), np.uint8)) > 0) & ~hole[sl]).astype(np.float32)
                    if rf.sum() > 200:
                        s2 = SY_MODEL_RING
                        diff = np.clip(cv2.GaussianBlur(tg[sl], (0, 0), 4) - cv2.GaussianBlur(eg[sl], (0, 0), 4), -60, 60)
                        bias = cv2.GaussianBlur(diff * rf, (0, 0), s2) / np.maximum(cv2.GaussianBlur(rf, (0, 0), s2), 1e-3)
                        tgt = eg[sl] + np.where(cv2.GaussianBlur(rf, (0, 0), s2) > 1e-3, bias, 0)
                num = cv2.GaussianBlur((tgt - p) * hf, (0, 0), SY_MODEL_TONE)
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


def fill_tiers(th, tg, eg, hole, forbid, ink=None, use_model=True, extra=None, patch_first=None):
    """Rebuild `hole` by preference, best first by the real-hole benchmark (bench_real: holes where
    a donor edition shows the real print): the model, then the dot-grid lock / patch rebuild; each
    must pass the rebuild checks. A locally confirmed phase fit can take a hole
    the model and patches both rejected. `extra`: areas otherwise pasted from the English page (line art,
    solid areas) that only the model may take. Returns (filled image, hole pixels no fill passed
    for, which get the English page, extra pixels the model took)."""
    extra = np.zeros_like(hole) if extra is None else extra
    avoid = forbid | hole | extra
    out = th.copy()
    pf, pfm = fill_patches(th, tg, eg, hole, forbid)
    if SY_LOCK:
        pf = lock_screens(th, tg, eg, hole, forbid, pf, ink)
    pg = cv2.cvtColor(pf, cv2.COLOR_BGR2GRAY)
    # (a square no clean donor was found for keeps the source's pixels, its lettering: never used)
    filled = pfm | (np.abs(pf.astype(np.int16) - th.astype(np.int16)).max(2) > 0)
    okp = rebuild_ok(pg, eg, tg, hole, avoid) & filled
    use_p = okp.copy()
    okm = np.zeros_like(hole)
    mf = model_fill(tg, eg, hole | extra) if use_model else None
    if mf is not None:
        okm = rebuild_ok(mf, eg, tg, hole | extra, avoid)
        if patch_first is not None:
            # a flat dot screen (round text floating on it): the source's own dots, copied on
            # their lattice, beat the model's softer ones
            okm &= ~(patch_first & okp)
        out[okm] = cv2.cvtColor(mf.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)[okm]
        use_p &= ~okm
    out[use_p] = pf[use_p]
    bad = hole & ~use_p & ~okm
    phase = np.zeros_like(hole)
    if SY_LOCK and patch_first is not None:
        target = bad & patch_first
        if SY_PHASE_PATCH:
            # round text floating on a dot screen the copied squares still break the dots up
            # into blotches (KB 140 p12): the fitted screen takes those squares too
            target |= use_p & patch_first
        if target.any():
            # A rejected patch can still be smooth screentone. Continue its measured source
            # phase before letting the English glow or soft dots fill the hole.
            screen, phase = phase_screens(tg, eg, target, avoid if ink is None else avoid | ink)
            out[phase] = screen[phase][:, None]
            bad &= ~phase
            use_p &= ~phase
    LAST_TIERS.update(model=okm, patch=use_p, phase=phase)
    return out, bad, okm & extra


def fill_stipple(th, tg, eg, target, forbid):
    """Copy fine source grain where both editions show an otherwise even stipple."""
    if not target.any():
        return th, target

    def grain(gray, detail):
        avg = lambda plane: cv2.boxFilter(plane, -1, (13, 13))
        smooth = cv2.GaussianBlur(gray, (0, 0), 3)
        tone = avg(smooth)
        variation = avg(smooth ** 2) - tone ** 2
        residual = gray - cv2.GaussianBlur(gray, (0, 0), 1)
        return tone, (variation < 64) & (avg(residual ** 2) > detail ** 2) & (tone > 70) & (tone < 240)

    en_tone, en_grain = grain(eg, 6)
    nearby_grain = cv2.dilate(en_grain.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    fine_tone = cv2.GaussianBlur(eg, (0, 0), 1.5)
    target = target & (en_grain | (nearby_grain & (fine_tone > 175) & (fine_tone < 230)))
    if not target.any():
        return th, target
    src_tone, src_grain = grain(tg, 20)
    clean = src_grain & ~forbid
    paired = clean & en_grain
    # Estimate the tone of the source print from nearby clean samples of the same grain.
    # A clean window in either print alone can be part of a caption or nearby line art.
    weight = cv2.GaussianBlur(paired.astype(np.float32), (0, 0), 40)
    target &= weight > 0.005
    if not target.any():
        return th, target
    bias = cv2.GaussianBlur(np.where(paired, src_tone - en_tone, 0), (0, 0), 40) / np.maximum(weight, 0.005)
    guide = np.where(en_grain, en_tone, fine_tone) + bias
    return fill_patches(th, tg, guide, target, ~clean)


def fill_caption_grain(th, tg, eg, target, forbid, glow, screen, dots, words, src_words):
    """Continue coarse grain where the English caption has obscured its tone or contrast."""
    # The edge of an outlined caption can sit outside the OCR line.
    caption = cv2.dilate(src_words.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
    target &= caption
    if not target.any():
        return th, target

    # A black patch of art can be mistaken for English ink over a source letter's
    # white outline. Protect the outlined glyphs by their own connected ink.
    ink = eg < 110
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    text_area = cv2.dilate(words.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    inside = np.bincount(labels[ink & text_area], minlength=n)
    glyph = (inside >= 0.8 * stats[:, 4]) & (stats[:, 4] >= 8)
    glyph &= (stats[:, 2] < 100) & (stats[:, 3] < 75)
    glyph[0] = False
    outline = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    target &= cv2.dilate(glyph[labels].astype(np.uint8), outline) == 0

    def texture(gray):
        tone = cv2.GaussianBlur(gray, (0, 0), 4)
        mean = cv2.boxFilter(tone, -1, (13, 13))
        variation = cv2.boxFilter(tone ** 2, -1, (13, 13)) - mean ** 2
        detail = gray - cv2.GaussianBlur(gray, (0, 0), 1)
        energy = cv2.boxFilter(detail ** 2, -1, (13, 13))
        return mean, variation, energy

    def periodic(gray, ring):
        if screen_lattice(gray, ring) is not None:
            return True
        # A ring can mix a grid with surrounding strokes. Check the supported
        # portions individually before allowing any out-of-phase patch copies.
        x, y, w, h = cv2.boundingRect(ring.astype(np.uint8))
        for ty in range(max(0, y - 16), y + h, 40):
            for tx in range(max(0, x - 16), x + w, 40):
                sl = np.s_[ty:ty + 80, tx:tx + 80]
                if ring[sl].sum() >= 900 and screen_lattice(gray[sl], ring[sl], N=256) is not None:
                    return True
        return False

    ts, tv, td = texture(tg)
    es, ev, ed = texture(eg)
    clean = ~forbid & (td > 22 ** 2)
    paper = ~forbid & (ts > 244) & (es > 244) & (td < 8 ** 2)
    dot_density = cv2.boxFilter(dots, -1, (19, 19))
    ink_density = cv2.boxFilter((tg < 200).astype(np.float32), -1, (19, 19))
    light_print = clean & (ts > 155) & (ts < 235) & (tv < 14 ** 2)
    light_print &= (dot_density > 0.05) & (dot_density > 0.75 * ink_density)
    # In the halo, the English white level cannot guide a patch. Use a local
    # continuation of the clean light print. In dark art, retain the English
    # shapes with the tone offset measured on comparable exposed grain.
    light = target & (es > 214) & (ev < 18 ** 2)
    light &= cv2.dilate(glow.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    dark = target & ~screen & (es < 125) & (ev < 25 ** 2) & (ed > 4 ** 2)
    nearby = (np.abs(ts - es) < 40) & (ed > 6 ** 2)
    dark_print = clean & (ts > 9) & (ts < 150) & (tv < 26 ** 2)
    if dark.any():
        # Directional strokes (such as hatching on black clothing) need to keep
        # their alignment. Use dark patches only where the detail is scattered.
        marks = (tg > 190).astype(np.uint8)
        _, mark_labels, mark_stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
        strokes = (mark_labels > 0) & (mark_stats[mark_labels, cv2.CC_STAT_AREA] > 25)
        dark_print &= ~strokes
        smooth = cv2.GaussianBlur(tg, (0, 0), 0.9)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        xx, yy, xy = (cv2.boxFilter(a, -1, (15, 15)) for a in (dx * dx, dy * dy, dx * dy))
        dark_print &= np.hypot(xx - yy, 2 * xy) < 0.55 * (xx + yy)
    out = th
    used = np.zeros_like(target)
    for wanted, samples, is_light in (
        (light, light_print & nearby, True),
        (dark, dark_print & nearby, False),
    ):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(wanted.astype(np.uint8), np.ones((21, 21), np.uint8)))
        for c in range(1, n):
            x, y, w, h, _ = stats[c]
            pad = SY_SEARCH + SY_PATCH
            sl = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
            take = wanted[sl] & (labels[sl] == c)
            sample = samples[sl]
            if take.sum() < 400 or sample.sum() < 300:
                continue
            distance = cv2.distanceTransform((~sample).astype(np.uint8), cv2.DIST_L2, 5)
            take &= distance < 54
            if is_light:
                to_paper = cv2.distanceTransform((~paper[sl]).astype(np.uint8), cv2.DIST_L2, 5)
                take &= distance < to_paper
            if not take.any():
                continue
            neighbourhood = cv2.dilate(take.astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
            ring = sample & neighbourhood
            # The English guide can erase the texture used to decide if a source grid is present.
            source_ring = light_print[sl] & neighbourhood if is_light else ring
            if ring.sum() < 300 or periodic(tg[sl], source_ring):
                continue
            weight = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 24)
            tone = ts[sl] if is_light else ts[sl] - es[sl]
            guide = cv2.GaussianBlur(np.where(ring, tone, 0), (0, 0), 24) / np.maximum(weight, 1e-3)
            if not is_light:
                guide += es[sl]
            fill, done = fill_patches(th[sl], tg[sl], guide, take, ~sample, occluded=forbid[sl])
            if done.any():
                if out is th:
                    out = th.copy()
                out[sl][done] = fill[done]
                used[sl] |= done
    return out, used


def hatch_detail(gray):
    """Local direction and strength of fine print, with broad art edges suppressed."""
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    dx = cv2.Sobel(detail, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(detail, cv2.CV_32F, 0, 1)
    xx, yy, xy, energy = (cv2.boxFilter(a, -1, (15, 15)) for a in (dx * dx, dy * dy, dx * dy, detail ** 2))
    return xx - yy, 2 * xy, xx + yy, energy


def least_squares(rows, wanted):
    """np.linalg.lstsq for very many rows of few columns, by way of the small matrix of their products."""
    rows, wanted = rows.astype(np.float64), wanted.astype(np.float64)
    products = rows.T @ rows
    if np.linalg.cond(products) < 1e10:
        return np.linalg.solve(products, rows.T @ wanted)
    return np.linalg.lstsq(rows, wanted, rcond=None)[0]


def _corrcoef_1d(a, b):
    """Bit-identical float(np.corrcoef(a, b)[0, 1]) for 1D arrays without intermediate vstack/conj copies."""
    n = a.size
    if n <= 1:
        return float(np.corrcoef(a, b)[0, 1])
    X = np.empty((2, n), np.float64)
    X[0] = a
    X[1] = b
    X -= X.mean(axis=1, keepdims=True)
    c = np.dot(X, X.T)
    c *= np.true_divide(1, n - 1)
    d0, d1 = c[0, 0], c[1, 1]
    if d0 <= 0.0 or d1 <= 0.0:
        return float(np.corrcoef(a, b)[0, 1])
    r = (c[0, 1] / np.sqrt(d0)) / np.sqrt(d1)
    return float(np.clip(r, -1.0, 1.0))


def match_caption_print(gray, source, sample):
    """Match a registered edition's tone and detail against the exposed source print."""
    tone = cv2.GaussianBlur(gray, (0, 0), 1)
    detail = gray - tone
    target = source - cv2.GaussianBlur(source, (0, 0), 1)
    corr = _corrcoef_1d(detail[sample], target[sample])
    if not corr >= 0.55:
        return None
    gray = donor_tone(gray, source, sample).astype(np.float32)
    tone = cv2.GaussianBlur(gray, (0, 0), 1)
    detail = gray - tone
    y, x = np.nonzero(sample)
    # The small residual filter allows for the warp's subpixel shift and lost sharpness.
    fit = ((y // 12 + x // 12) % 3) != 0
    n_fit = int(np.count_nonzero(fit))
    if min(n_fit, len(y) - n_fit) < 100:
        return gray, corr
    yf, xf = y[fit], x[fit]
    padded = cv2.copyMakeBorder(detail, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    rows_T = np.empty((11, n_fit), np.float64)
    rows_T[0] = 1.0
    rows_T[1] = tone[yf, xf]
    idx = 2
    for dy in range(3):
        for dx in range(3):
            rows_T[idx] = padded[yf + dy, xf + dx]
            idx += 1
    wanted = source[yf, xf].astype(np.float64)
    products = rows_T @ rows_T.T
    if np.linalg.cond(products) < 1e10:
        coefficients = np.linalg.solve(products, rows_T @ wanted)
    else:
        coefficients = np.linalg.lstsq(rows_T.T, wanted, rcond=None)[0]
    matched = (coefficients[0] + coefficients[1] * tone +
               cv2.filter2D(detail, -1, coefficients[2:].reshape(3, 3))).clip(0, 255)
    yc, xc = y[~fit], x[~fit]
    actual = source[yc, xc]
    if np.mean((matched[yc, xc] - actual) ** 2) >= np.mean((gray[yc, xc] - actual) ** 2):
        matched = gray
    return matched.astype(np.float32), corr


def caption_glyphs(english, words):
    """Separate outlined English ink from hatching before replacing caption art."""
    ink = english < 85
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    near = cv2.dilate(words.astype(np.uint8), ring) > 0
    inside = np.bincount(labels[ink & near], minlength=n)
    core = np.bincount(labels[english < 45], minlength=n)
    _, _, width, height, area = stats.T
    candidate = (inside >= 0.8 * area) & (area >= 8) & (width < 100) & (height < 75)
    candidate[0] = False
    glyph = candidate & (core >= 0.7 * area)

    # Thin letters and the dots over them can be mostly antialiased. A clear
    # outline is independent evidence for the whole component, even on dark art.
    # Skip the first pixel of antialiasing. Hatching usually crosses this rim.
    inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for i in np.flatnonzero(candidate & ~glyph):
        x, y, w, h, _ = stats[i]
        if x < 3 or y < 3 or x + w + 3 > ink.shape[1] or y + h + 3 > ink.shape[0]:
            continue
        sl = np.s_[y - 3:y + h + 3, x - 3:x + w + 3]
        part = (labels[sl] == i).astype(np.uint8)
        rim = cv2.dilate(part, ring) > cv2.dilate(part, inner)
        glyph[i] = (english[sl][rim] > 215).mean() >= 0.90
    return glyph[labels]


def repair_caption_texture(out, source, english, active, protected, forbid, coarse, words, dots, donors):
    """Continue stipple and hatching under captions, recording the ink for final rendering."""
    repaired = np.zeros_like(active)
    caption_edges = np.zeros_like(active)
    caption_outline = np.zeros_like(active)
    # The source-texture repair needs a narrow separation halo. The global
    # screen-text ring is intentionally wider for isolated sound effects.
    caption_ring = 3
    if len(donors) < 2 or not coarse.any():
        return repaired, caption_edges, caption_outline

    def grow(mask, radius):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        return cv2.dilate(mask.astype(np.uint8), kernel) > 0

    active = active & ~protected
    _, labels, stats, _ = cv2.connectedComponentsWithStats(grow(active, 8).astype(np.uint8))
    counts = np.bincount(labels[coarse], minlength=len(stats))
    for i in np.flatnonzero(counts[1:] >= 800) + 1:
        x, y, w, h, _ = stats[i]
        sl = np.s_[max(0, y - 64):y + h + 64, max(0, x - 64):x + w + 64]
        group = labels[sl] == i
        target = group & active[sl]
        src = cv2.cvtColor(source[sl], cv2.COLOR_BGR2GRAY).astype(np.float32)
        eng = english[sl]
        clean = ~forbid[sl] & grow(group, 60)
        bx = lambda a: cv2.boxFilter(a, -1, (15, 15))
        tone = cv2.GaussianBlur(src, (0, 0), 3)
        direction_x, direction_y, gradient, detail = hatch_detail(src)
        # The stipple fill has already ruled out a repeating grid. Require both
        # well-supported sky grain and fine directional print next to the same caption.
        hatch = clean & grow(group, 24) & (tone > 35) & (tone < 170) & (detail > 27 ** 2)
        hatch &= (bx(tone ** 2) - bx(tone) ** 2 < 25 ** 2)
        hatch &= np.hypot(direction_x, direction_y) > 0.65 * gradient
        if hatch.sum() < 600 or np.count_nonzero(clean & (bx(dots[sl]) > 0.06)) < 2000:
            continue
        vx, vy = direction_x[hatch].mean(), direction_y[hatch].mean()
        length = np.hypot(vx, vy)
        if length < 0.5 * gradient[hatch].mean():
            continue
        vx, vy = vx / length, vy / length

        glyph = caption_glyphs(eng, words[sl]) & group
        if glyph.sum() < 200:
            continue
        silhouette = glyph.astype(np.uint8)
        contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(silhouette, contours, -1, 1, cv2.FILLED)
        distance = cv2.distanceTransform(1 - silhouette, cv2.DIST_L2, 5)

        source_tone = cv2.GaussianBlur(src, (0, 0), 2)
        clean &= detail > 16 ** 2
        references = []
        for gray, valid in donors:
            dm = gray[sl].astype(np.float32)
            sample = clean & valid[sl] & (np.abs(cv2.GaussianBlur(dm, (0, 0), 2) - source_tone) < 24)
            if sample.sum() < 4000:
                continue
            fitted = match_caption_print(dm, src, sample)
            if fitted is not None:
                art, corr = fitted
                references.append((corr, art, cv2.GaussianBlur(art, (0, 0), 2.5), valid[sl]))
        if len(references) < 2 or max(ref[0] for ref in references) < 0.88:
            continue

        rebuilt = src.copy()
        used = np.zeros_like(group)
        eng_tone = cv2.GaussianBlur(eng, (0, 0), 2.5)
        src_fine = cv2.GaussianBlur(src, (0, 0), 1)
        for corr, art, tone, valid in sorted(references, key=lambda ref: -ref[0]):
            if corr < 0.80:
                continue  # A softer edition only confirms what is printed at the same spot.
            hx, hy, gradient, detail = hatch_detail(art)
            aligned = (hx * vx + hy * vy > 0.42 * gradient) & (detail > 17 ** 2)
            backed = np.zeros_like(group)
            for _, other, other_tone, other_valid in references:
                if other is art:
                    continue
                agreement = np.abs(tone - other_tone) < np.where(tone < 170, 30, 17)
                agreement = ~grow(~agreement, 2) | (aligned & (tone < 135) & (other_tone < 125))
                backed |= other_valid & agreement
            backed |= (distance > caption_ring + 7) & ~grow(np.abs(tone - eng_tone) >= 15, 3)
            backed |= ~grow(cv2.boxFilter(np.abs(cv2.GaussianBlur(art, (0, 0), 1) - src_fine),
                                          -1, (7, 7)) >= 10, 1)
            take = valid & backed & target & ~used
            rebuilt[take] = art[take]
            used |= take
        outline = np.clip(caption_ring + 0.5 - distance, 0, 1)
        visible = target & (outline == 0)
        if not visible.any() or np.count_nonzero(used & visible) < 0.90 * visible.sum():
            continue

        # Retain source pixels where the registered donor confirms that the old
        # caption never touched the print, including small breaks in the mask edge.
        same = cv2.boxFilter(np.abs(cv2.GaussianBlur(rebuilt, (0, 0), 1.5) -
                                     cv2.GaussianBlur(src, (0, 0), 1.5)), -1, (7, 7)) <= 13
        same = ~grow(~same, 1)
        window = out[sl]
        # a donor edition's own lettering: light where both the source and the English print are
        # dark (white letter strokes inside solid black, KB 140 p3). Never pasted
        foreign = grow((rebuilt > 150) & (cv2.GaussianBlur(eng, (0, 0), 2) < 90) &
                       (cv2.GaussianBlur(src, (0, 0), 2) < 90), 2)
        keep_source = used & same
        paste_donor = used & ~same & ~foreign
        used &= ~(foreign & ~same)
        window[keep_source] = source[sl][keep_source]
        window[paste_donor] = rebuilt[paste_donor, None].astype(np.uint8)
        paint = group & ~protected[sl] & (outline > 0)
        weight = outline[paint, None]
        window[paint] = np.rint(window[paint] * (1 - weight) + 255 * weight).astype(np.uint8)
        edge = paint & grow(glyph, 1)
        window[edge] = np.minimum(255, eng[edge, None] * (255.0 / 225)).astype(np.uint8)
        # Keep a fallback in the fill for feathered areas. Where the mask is
        # solid, let the normal lettering pass sample the unsharpened strokes.
        caption_edges[sl] |= edge
        caption_outline[sl] |= paint & (outline > 0) & ~glyph
        repaired[sl] |= used | paint
    return repaired, caption_edges, caption_outline


def caption_underprint(out, source, guide, caption, lettering, donors, protected=None):
    """Keep fine outlines through a screen where a source caption was erased.

    A low-resolution English halftone looks like grey paper. Compare the *blurred*
    print to that guide, then take the registered donor's actual dots and outlines
    together. An independent edition must agree before any ink can be introduced.
    """
    if len(donors) < 2 or not caption.any():
        return
    _, groups, boxes, _ = cv2.connectedComponentsWithStats(cv2.dilate(caption.astype(np.uint8), np.ones((13, 13), np.uint8)))
    for i, (x, y, w, h, count) in enumerate(boxes[1:], 1):
        if count < 1800 or w > 640 or h > 420:
            continue
        sl = np.s_[max(y - 110, 0):y + h + 110, max(x - 110, 0):x + w + 110]
        part = groups[sl] == i
        allowed = part & caption[sl] & ~lettering[sl]
        if protected is not None:
            allowed &= ~protected[sl]
        if allowed.sum() < 900:
            continue
        src = source[sl].astype(np.float32)
        eng = guide[sl].astype(np.float32)
        blur = lambda plane: cv2.GaussianBlur(plane, (0, 0), 1.6)
        avg = lambda plane: cv2.boxFilter(plane, -1, (11, 11))
        ref = blur(eng)
        # A broad strip of regular dots in the unlettered margin distinguishes
        # this from caption paper or hatching interspersed with white space.
        tone = blur(src)
        sample = ~caption[sl] & ~lettering[sl] & (np.abs(tone - ref) < 16)
        sample &= (tone > 145) & (tone < 235) & (avg((src - tone) ** 2) > 25 ** 2)
        sample &= avg(tone ** 2) - avg(tone) ** 2 < 8 ** 2
        exposed = ~caption[sl] & ~lettering[sl] & (np.abs(tone - ref) < 16)
        if protected is not None:
            # An outlined caption can move off dark hatching. Only rebuild
            # the exposed texture, clear of any English white outline.
            dark = cv2.dilate((part & caption[sl]).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            dark &= ~protected[sl] & (cv2.dilate(eng, np.ones((5, 5), np.uint8)) < 205)
            dark &= (ref < 120) & (avg((src-ref)**2) > 40**2)
            dark &= avg(np.abs(src - out[sl][..., 0])) > 14
            if dark.sum() >= 1000:
                sample |= exposed & (tone > 15) & (tone < 135) & (avg((src-tone)**2) > 22**2)
            else:
                dark = None
        else:
            dark = None
        if sample.sum() < 1800:
            continue
        sample |= exposed & (tone < 145)
        candidates = []
        for gray, valid in donors:
            a = gray[sl].astype(np.float32)
            if not valid[sl][part | sample].all():
                continue
            fitted = match_caption_print(a, src, sample)
            if fitted is not None:
                art, corr = fitted
                candidates.append((corr, art, blur(art)))
        if len(candidates) < 2:
            continue
        current = blur(cv2.cvtColor(out[sl], cv2.COLOR_BGR2GRAY).astype(np.float32))
        damage = np.abs(current - ref) > 17
        for corr, art, smoothed in sorted(candidates, key=lambda item: -item[0]):
            if corr < 0.78:
                break
            error = np.abs(smoothed - ref)
            backed = np.zeros_like(part)
            for _, other, other_tone in candidates:
                if other is not art:
                    backed |= avg(np.abs(smoothed - other_tone)) < 13
            safe = (avg(error) < 17) & (error < 48) & backed
            if dark is not None:
                # Two donors must agree with the low-resolution English
                # background. Never carry a donor's own caption across.
                patch = dark & safe
                out[sl][patch] = np.rint(art[patch, None]).astype(np.uint8)
                dark &= ~patch
            safe = cv2.erode(safe.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            better = safe & damage & (error + 9 < np.abs(current - ref)) & allowed
            take = (cv2.dilate(better.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0) & allowed & safe
            out[sl][take] = np.rint(art[take, None]).astype(np.uint8)
            allowed &= ~take


def caption_donor_art(source, english, region, exposed, donors):
    """Pick a locally registered print backed by the English art and another edition."""
    source_tone = cv2.GaussianBlur(source, (0, 0), 2)
    english_tone = cv2.GaussianBlur(english, (0, 0), 2)
    detail = hatch_detail(source)[3] > 14 ** 2
    size = region.sum()
    references = []
    for gray, valid in donors:
        if not valid[region].all():
            continue
        gray = gray.astype(np.float32)
        tone = cv2.GaussianBlur(gray, (0, 0), 2)
        sample = exposed & valid & detail & (np.abs(tone - source_tone) < 24)
        if sample.sum() < 4000:
            continue
        fitted = match_caption_print(gray, source, sample)
        if fitted is not None:
            art, corr = fitted
            references.append((corr, art, cv2.GaussianBlur(art, (0, 0), 2)))

    for corr, art, tone in sorted(references, key=lambda ref: -ref[0]):
        if corr < DN_CORR:
            break
        # Test the full caption so a patch from a donor's own caption cannot pass.
        agree = np.abs(tone - english_tone) < DN_TOL
        if np.count_nonzero(agree & region) < 0.95 * size:
            continue
        for _, other, other_tone in references:
            if other is art:
                continue
            backed = np.abs(tone - other_tone) < DN_TOL
            backed = cv2.erode(backed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if backed[region].all():
                return art
    return None


def repair_separate_captions(out, source, english, alpha, words, src_words, protected, donors):
    """Restore print where the two editions place a floating caption in separate spots."""
    repaired = np.zeros_like(protected)
    caption_ring = 3
    if words is None or src_words is None:
        return repaired

    active = alpha > 0.05
    _, labels, stats, _ = cv2.connectedComponentsWithStats(active.astype(np.uint8))
    src_count = np.bincount(labels[src_words & active], minlength=len(stats))
    en_count = np.bincount(labels[words & active], minlength=len(stats))
    area = stats[:, cv2.CC_STAT_AREA]
    erased = (src_count > 0.25 * area) & (en_count == 0)
    added = (en_count > 0.25 * area) & (src_count == 0)
    candidates = np.flatnonzero((erased | added) & (area >= 4000))
    for i in candidates:
        x, y, w, h, _ = stats[i]
        sl = np.s_[max(0, y - 45):y + h + 45, max(0, x - 45):x + w + 45]
        region = labels[sl] == i
        if np.any(region & protected[sl]):
            continue
        src = cv2.cvtColor(source[sl], cv2.COLOR_BGR2GRAY).astype(np.float32)
        eng = english[sl]
        eng_tone = cv2.GaussianBlur(eng, (0, 0), 3)
        if erased[i]:
            if not donors or len(donors) < 2:
                continue
            # Light exposed art can pass for paper. Require fine marks through
            # most of the English patch before restoring that print (the crater rim).
            if (eng_tone[region] > 218).mean() < 0.65 or (hatch_detail(eng)[3][region] > 10 ** 2).mean() < 0.60:
                continue
            ring = cv2.dilate(region.astype(np.uint8), np.ones((89, 89), np.uint8)) > 0
            exposed = ring & (alpha[sl] <= 0.02) & ~words[sl] & ~src_words[sl]
            art = caption_donor_art(src, eng, region, exposed, [(gray[sl], valid[sl]) for gray, valid in donors])
            if art is None:
                continue
            weight = alpha[sl][region, None]
            restored = source[sl][region] * (1 - weight) + art[region, None] * weight
        else:
            tone = cv2.GaussianBlur(src, (0, 0), 3)
            avg = lambda plane: cv2.boxFilter(plane, -1, (21, 21))
            grain = (tone > 140) & (tone < 225) & (hatch_detail(src)[3] > 20 ** 2)
            grain &= avg(tone ** 2) - avg(tone) ** 2 < 14 ** 2
            # Over an intact screen the English halo is replaced by the source's
            # own print, with a white outline drawn around the English ink.
            if grain[region].mean() < 0.75 or (eng_tone[region] - tone[region] > 18).mean() < 0.35:
                continue
            ink = eng < 105
            n, glyphs, shapes, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
            in_words = cv2.dilate(words[sl].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            count = np.bincount(glyphs[ink & in_words & region], minlength=n)
            _, _, width, height, size = shapes.T
            glyph = (count >= 0.9 * size) & (size >= 8) & (width < 100) & (height < 75)
            glyph[0] = False
            ink = glyph[glyphs]
            if ink.sum() < 200:
                continue
            contours, _ = cv2.findContours(ink.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            silhouette = cv2.drawContours(ink.astype(np.uint8), contours, -1, 1, cv2.FILLED)
            distance = cv2.distanceTransform(1 - silhouette, cv2.DIST_L2, 5)
            outline = np.clip(caption_ring + 0.5 - distance[region, None], 0, 1)
            restored = source[sl][region] * (1 - outline) + 255 * outline
            edge = (cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)[region]
            restored[edge] = np.minimum(255, eng[region][edge, None] * (255.0 / 225))
        out[sl][region] = np.rint(restored).astype(np.uint8)
        repaired[sl] |= region
    return repaired


def shared_balloon_paper(source, english, glow, dots):
    """Find enclosed paper with a matching outline in both editions near a suspected glow."""
    paper = np.zeros_like(glow)
    if not glow.any():
        return paper

    def components(gray):
        return cv2.connectedComponentsWithStats((gray > 235).astype(np.uint8), connectivity=4)[1:3]

    def interior(labels, shape, label):
        x, y, w, h, _ = shape
        region = (labels[y:y + h, x:x + w] == label).astype(np.uint8)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(region, contours, -1, 1, cv2.FILLED)
        return region > 0

    height, width = source.shape

    def enclosed(shape):
        x, y, w, h, area = shape
        return area >= 1000 and x > 0 and y > 0 and x + w < width and y + h < height

    src_labels, src_shapes = components(source)
    candidates = [i for i in np.unique(src_labels[glow]) if i and enclosed(src_shapes[i])]
    if not candidates:
        return paper
    en_labels, en_shapes = components(english)
    for i in candidates:
        x, y, w, h, _ = src_shapes[i]
        sl = np.s_[y:y + h, x:x + w]
        src = interior(src_labels, src_shapes[i], i)
        # A white region around sparse stipple can be connected too.
        if dots[sl][src].mean() >= 0.01:
            continue
        counts = np.bincount(en_labels[sl][src])
        if len(counts) < 2:
            continue
        j = counts[1:].argmax() + 1
        if not enclosed(en_shapes[j]):
            continue
        ex, ey, ew, eh, _ = en_shapes[j]
        x0, y0 = max(x, ex), max(y, ey)
        x1, y1 = min(x + w, ex + ew), min(y + h, ey + eh)
        eng = interior(en_labels, en_shapes[j], j)
        common = src[y0 - y:y1 - y, x0 - x:x1 - x] & eng[y0 - ey:y1 - ey, x0 - ex:x1 - ex]
        if common.sum() >= 0.90 * max(src.sum(), eng.sum()):
            paper[y0:y1, x0:x1] |= common
    return paper


def restore_caption_screen(out, source, composed, target, clean, donors):
    """Continue the source dot phase where another edition exposes the print."""
    used = np.zeros_like(target)
    ellipse = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    _, groups, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(target.astype(np.uint8), ellipse(11)))
    tone = cv2.GaussianBlur(source, (0, 0), 2.5)
    clean = (cv2.erode(clean.astype(np.uint8), ellipse(2)) > 0) & (np.abs(cv2.Laplacian(tone, cv2.CV_32F)) < 4)
    for group, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if max(w, h) > 640 or min(w, h) < 24:
            continue
        pad = 96
        sl = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        wanted = target[sl] & (groups[sl] == group)
        if wanted.sum() < 90:
            continue
        distance = cv2.distanceTransform((~wanted).astype(np.uint8), cv2.DIST_L2, 5)
        ring = clean[sl] & (distance < pad)
        if ring.sum() < 1500:
            continue
        src = source[sl]
        fitted = _fit_screen(src, src - tone[sl], ring, None)
        if fitted is None:
            continue
        center, freq, coeff = fitted
        around = distance < 17
        design = _screen_design(np.column_stack(np.nonzero(around)) - center, freq)
        art = np.full_like(src, np.median(tone[sl][ring]))
        art[around] = np.clip(design @ coeff, 0, 255)
        detail = lambda a: a - cv2.GaussianBlur(a, (0, 0), 2)
        avg = lambda a: cv2.boxFilter(a, -1, (11, 11))
        pattern = detail(art)
        energy = avg(pattern ** 2)
        exposed = np.zeros_like(wanted)
        for gray, valid in donors:
            residual = detail(gray[sl].astype(np.float32))
            product = avg(pattern * residual)
            strength = avg(residual ** 2)
            exposed |= valid[sl] & (product > 0.16 * energy) & (product > 0.55 * np.sqrt(np.maximum(energy * strength, 0)))
        # A registered print's actual dots confirm the screen, even where the source's
        # letters cover it all the way to a strand of hair (OP 1197 p5).
        support = cv2.morphologyEx(exposed.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(4))
        support = cv2.dilate(support, ellipse(3)) > 0
        weak = avg(pattern * detail(composed[sl])) < 0.58 * energy
        take = wanted & support & weak
        out[sl][take] = np.rint(art[take, None]).astype(np.uint8)
        used[sl] |= take
    return used


def restore_caption_strands(out, source, english, composed, area, words, donors):
    """Restore fine upright strokes confirmed through an English caption's halo."""
    grow = lambda a, r: cv2.dilate(a.astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    fine = cv2.GaussianBlur(english, (0, 0), 1)
    ridge = (fine < 207) & (cv2.GaussianBlur(english, (0, 0), 5) - fine > 15)
    joined = cv2.morphologyEx(ridge.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    w, h, size = stats[:, 2:].T
    thin = (h >= 40) & (w < 0.7 * h) & (size < 9 * h)
    thin[0] = False
    rim = grow((english < 105) & ~thin[labels], SY_RING)
    candidate = area & ~words & ~rim & ridge & thin[labels] & (composed > english + 20)
    if not candidate.any():
        return candidate
    support = np.zeros_like(joined)
    for gray, valid in [(source, None), *donors]:
        gray = gray.astype(np.float32, copy=False)
        dusk = cv2.GaussianBlur(gray, (0, 0), 2)
        ink = (dusk < 170) & (cv2.GaussianBlur(gray, (0, 0), 5) - cv2.GaussianBlur(gray, (0, 0), 1) > 18)
        if valid is not None:
            ink &= valid
        support += grow(ink, 2)
    # Follow the aligned English stroke where the dot repair faded it (the hair on OP 1197 p5).
    take = candidate & (support >= 2)
    out[take] = english[take, None].astype(np.uint8)
    return take


def paper_kept(source, mask, strokes):
    """Keep the parts of a tone rebuild whose print round them is screen, not bare paper.

    The screen round English lettering can only be continued where the Portuguese print shows
    dots: where the print just outside a rebuilt region is white paper, the region is a balloon
    or a margin, so it stays white (KB 140 p6's bubble, KB 139 p0's credit strip). The print's
    own strokes are left out of the ring, so only the print that was erased decides.
    """
    ellipse = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    detail = source - cv2.GaussianBlur(source, (0, 0), 2)
    notes = cv2.dilate(strokes.astype(np.uint8), ellipse(2)) > 0
    _, regions, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    decided = np.ones(len(stats), bool)
    for region, (x, y, w, h, size) in enumerate(stats[1:], 1):
        if size < 40:
            continue
        sl = np.s_[max(0, y - 10):y + h + 10, max(0, x - 10):x + w + 10]
        here = (regions[sl] == region).astype(np.uint8)
        ring = cv2.dilate(here, ellipse(8)) > 0
        ring &= ~(cv2.dilate(here, ellipse(3)) > 0) & ~notes[sl]
        if ring.sum() < 60:
            continue
        paper = np.mean(source[sl][ring] >= 235)
        speck = np.mean(np.abs(detail[sl][ring]) > 10)
        if paper >= 0.9 and speck < 0.25:
            decided[region] = False
    return decided[regions]


def restore_screen_halos(out, source, english, english_tone, letter, soft, area, dots, strokes,
                         words, src_words, donors):
    """Restore the original screen outside the actual English glyph outlines."""
    ellipse = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    rim = cv2.dilate((english < 128).astype(np.uint8), ellipse(SY_RING)) > 0
    pale = area & (english_tone > 220) & ~rim
    if not pale.any():
        return pale
    # The flat-letter paste can leave white between lines on regular print (OP 1197 p5).
    composed = np.where(letter & (soft < 0.5), english, cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))
    bright = pale & (cv2.GaussianBlur(composed, (0, 0), 2.25) > 221)
    wide = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, ellipse(4))
    _, groups, stats, _ = cv2.connectedComponentsWithStats(wide)
    broad = stats[:, cv2.CC_STAT_AREA] >= 60
    broad[0] = False
    target = pale & (cv2.dilate(broad[groups].astype(np.uint8), ellipse(6)) > 0)
    target &= paper_kept(source, target, strokes)
    if not target.any():
        return target

    # The text mask spans intact print as well. Use exposed dots within it when the
    # local tone is stable and the screen fit can verify their phase.
    tone = cv2.GaussianBlur(source, (0, 0), 2.5)
    avg = lambda a: cv2.boxFilter(a, -1, (13, 13))
    clean = (avg(dots) > 0.055) & (tone > 155) & (tone < 232)
    clean &= (avg(tone ** 2) - avg(tone) ** 2 < 13 ** 2)
    clean &= cv2.dilate(strokes.astype(np.uint8), ellipse(3)) == 0
    art, used = phase_screens(source, english, target, ~clean | target, blank=True)
    art[used & clean] = source[used & clean]
    out[used] = art[used, None].astype(np.uint8)
    if words is not None and src_words is not None and donors:
        # In a wide caption the usable print can lie beyond the first fitting ring.
        # Keep the continuation near the erased source lettering and outside the English rim.
        overlap = cv2.dilate(src_words.astype(np.uint8), ellipse(28)) > 0
        vicinity = cv2.dilate(target.astype(np.uint8), ellipse(34)) > 0
        remaining = area & overlap & vicinity & ~used
        outside = cv2.dilate((english < 115).astype(np.uint8), ellipse(max(1, SY_RING - 2))) == 0
        faded = remaining & outside & (english > 177) & (cv2.GaussianBlur(composed, (0, 0), 2) > 185)
        faded &= paper_kept(source, faded, strokes)
        used |= restore_caption_screen(out, source, composed, faded, clean, donors)
        used |= restore_caption_strands(out, source, english, composed, area & ~used, words, donors)
    return used


def synth_holes(th, en_c, alpha, words=None, src_words=None, donors=None):
    """Where the source has its own lettering and the English page shows art, rebuild that art
    from the source print itself instead of pasting the softer upscaled English pixels.

    A hole pixel is one the English page would replace (alpha) where the English page is not
    lettering: lettering is ink or paper with no texture, art is grey or textured. Each square of a
    hole is filled with the nearby source square that best continues the pixels already there and
    whose blurred tone best matches the English page at that spot, so screentone keeps the source
    grain and art keeps the English shapes. Returns the filled source image, hole weights,
    English paste mask, the lettering pixels that can be pasted opaque on solid print, and the
    row-of-marks pixels rebuilt from the print (which the display-line pass must leave alone).
    """
    H, W = alpha.shape
    source = th
    eg = cv2.cvtColor(en_c, cv2.COLOR_BGR2GRAY).astype(np.float32)
    english = eg
    sg_orig = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
    tg = sg_orig.astype(np.float32)
    tg_orig = tg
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
    # the English letterer's soft glow round text floating on screentone (OP 1197 p3): a light
    # haze well past a letter's outline, where the source print shows dots. It is lettering, not
    # art: the English page is no guide there (it would pass for a bubble's paper and be pasted
    # whole), so the guide is the English tone from round the glow, and the glow is rebuilt
    # (round the letters of Lens's English lines only, and only where the source print is a dot
    # screen: small separate specks, not the strokes of its own lettering on paper)
    txt = eink & words.astype(np.uint8) if words is not None else np.zeros_like(eink)
    near = native.grow_round(txt, SY_GLOW)
    # (the English letters: its ink, and inside its text boxes any dark pixel, a letter lying
    # over a source letter is not "ink on light print")
    eltr = eink | ((words > 0) & (eb < 120)).astype(np.uint8) if words is not None else eink
    core = cv2.dilate(eltr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    e3, t3 = cv2.GaussianBlur(eg, (0, 0), 3), cv2.GaussianBlur(tg, (0, 0), 3)
    sdark = (tg < 200).astype(np.uint8)
    sn, slab, sst, _ = cv2.connectedComponentsWithStats(sdark, connectivity=8)
    speck = np.zeros(sn, bool)
    speck[1:] = sst[1:, 4] <= 30
    dots = (speck[slab] & (sdark > 0)).astype(np.float32)
    # A few punctuation dots can fill a small window. Require specks across the surrounding print
    # before growing a screen mask across the letters.
    dot_density = cv2.boxFilter(dots, -1, (101, 101))
    screen = (cv2.boxFilter(dots, -1, (25, 25)) > 0.03) & (dot_density > 0.01)
    # (across the source's own letters, which interrupt its dots)
    screen = cv2.dilate(screen.astype(np.uint8), np.ones((31, 31), np.uint8))
    # (and the source's own text lines on it, which hold no specks across their whole height:
    # a gap narrower than a bubble, closed)
    screen = cv2.morphologyEx(screen, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))) > 0
    if SY_GLOW_LIT >= 0:
        near_n = native.grow_round(txt, SY_GLOW_NEAR)
        glow = (near_n | (near & (e3 - t3 > SY_GLOW_LIT))) & ~core & (e3 - t3 > SY_GLOW_GAP) & screen
    else:
        glow = near & ~core & (e3 - t3 > SY_GLOW_GAP) & screen
    glow = cv2.morphologyEx(glow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    # a glow is light English print over source tone: not where the source print is paper itself
    # (a credit strip both editions share, KB 139 p0), nor where the English page is dark (a black
    # SFX balloon round white letters, OP 1198 p12)
    glow &= (t3 < SY_GLOW_SRCPAPER) & (e3 > SY_GLOW_EDARK)
    glow = cv2.morphologyEx(glow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    # The grown screen reaches into real balloon paper. Restore that paper at
    # the end so the rebuild keeps the same context along the outline.
    balloon_paper = shared_balloon_paper(tg, eg, glow, dots)
    balloon_paper &= (eg > 245) & (alpha > 0.05)
    # Include the feather around fills that grew past the detected glow.
    balloon_paper &= cv2.dilate(glow.astype(np.uint8), np.ones((27, 27), np.uint8)) > 0

    def narrow_diagonals(labels, stats):
        _, _, width, height, area = stats.T
        line = (width >= 32) & (height >= 16) & (height > 0.3 * width) & (width > 0.7 * height)
        line &= area < 0.15 * width * height
        line[0] = False
        strokes = line[labels]
        band = cv2.dilate(strokes.astype(np.uint8), np.ones((7, 7), np.uint8))
        n, groups = cv2.connectedComponents(band)
        _, first = np.unique(labels[strokes], return_index=True)
        counts = np.bincount(groups[strokes][first], minlength=n)
        return counts[groups] >= 3

    def finish(out, soft, letter, opaque):
        out[balloon_paper] = en_c[balloon_paper]
        soft[balloon_paper] = 1
        if glow.any():
            fringe = cv2.dilate(glow.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            rebuilt = fringe & (soft > 0) & (alpha > 0.05) & ~(balloon_paper | eletter)
            # The grown screen can reach into lettering on white paper (credits in a margin).
            white = cv2.boxFilter((english >= 248).astype(np.float32), -1, (21, 21)) > 0.95
            margin = np.logical_and.accumulate(white, axis=0)
            margin |= np.logical_and.accumulate(white[::-1], axis=0)[::-1]
            paper = margin & (alpha > 0.05) & (dot_density < 0.025) & (english >= 248) & ~eletter
            paper &= (soft > 0) | (source[..., 0] < 248)
            # Use the source print where both editions show a group of fine strokes (speed lines).
            _, en_labels, en_stats, _ = cv2.connectedComponentsWithStats((english < 200).astype(np.uint8))
            lines = rebuilt & narrow_diagonals(slab, sst) & narrow_diagonals(en_labels, en_stats)
            out[paper] = 255
            out[lines] = source[lines]
            repaired = paper | lines
            soft[repaired] = 1
            letter &= ~repaired
            opaque &= ~repaired
        if SY_RESTYLE:
            repaired = repair_separate_captions(out, source, english, alpha, words, src_words, balloon_paper, donors)
            if SY_LOCK and glow.any():
                region = near & screen & (alpha > 0.05) & ~(balloon_paper | repaired)
                repaired |= restore_screen_halos(out, tg_orig,
                                                 english, e3, letter, soft, region, dots, (sdark > 0) & ~speck[slab],
                                                 words, src_words, donors)
            soft[repaired] = 1
            letter &= ~repaired
            opaque &= ~repaired
        return out, soft, letter, opaque & ~balloon_paper

    if glow.sum() > 400:
        # the guide there: the source print's own tone, its lettering left out (6 px blur)
        fr = (cv2.dilate(sink, np.ones((7, 7), np.uint8)) == 0).astype(np.float32)
        wsum = cv2.GaussianBlur(fr, (0, 0), 6)
        tone = cv2.GaussianBlur(tg * fr, (0, 0), 6) / np.maximum(wsum, 1e-3)
        eg = eg.copy()
        eg[glow] = np.where(wsum[glow] > 0.05, tone[glow], e3[glow])
    else:
        glow[:] = False
    if words is not None:
        # inside an English box: its ink and paper, and whatever a white outline encloses (the
        # black stroke of an outlined letter can match dark art)
        # (true paper: light upscaled screentone is near 200 and not an outline)
        wl = (words & (np.abs(eb - tb) > SY_INK) & (eb > 225)).astype(np.uint8)
        wl = cv2.morphologyEx(wl, cv2.MORPH_CLOSE, k3)
        cs, _ = cv2.findContours(wl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(wl, cs, -1, 1, cv2.FILLED)
        wl |= (words & ~etex & ((eb < 100) | (eb > 190))).astype(np.uint8)
        # (a box's light pixels are its paper only off screentone: on the source's dots they are
        # the glow, or the English print round it)
        wl &= (~(glow | (screen & near & ~core))).astype(np.uint8)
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
    hole |= glow
    hole &= (alpha > 0.05) & ~letter
    # where the English page is plain paper or solid black there is no grain to rebuild: it is
    # pasted as is (a bubble's paper), and only holes over textured art are rebuilt from the source
    m1 = cv2.GaussianBlur(eg, (0, 0), 3)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(eg * eg, (0, 0), 3) - m1 * m1, 0))
    plain = (sd < SY_PLAIN) & ((m1 > 200) | (m1 < 50))
    # flat English areas (a bubble: paper and ink, little grey) are pasted whole, with their
    # punctuation and the letters' antialiased edges
    binary = cv2.boxFilter(((eg > 60) & (eg < 200)).astype(np.float32), -1, (21, 21)) < SY_FLAT
    flat = binary & (cv2.boxFilter((eg > 200).astype(np.float32), -1, (21, 21)) > 0.5)
    # letters' thick strokes inside a bubble are not white, but the bubble encloses them
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    # Both prints show the same solid background behind the text. Look past the glyphs for
    # screen dots on light print, since the source's white outlines can look like bubble paper.
    majority = lambda m: cv2.boxFilter(m.astype(np.float32), -1, (61, 61)) > 0.5
    paper = majority(tg > 200) & majority(eg > 200) & (cv2.boxFilter(dots, -1, (81, 81)) < 0.01)
    black = binary & majority(tg < 60) & majority(eg < 60)
    solid = (binary & paper) | black
    # A blur across the black background can make a white glyph face look like art to rebuild.
    white_letters = black & (eg > 215) & words if words is not None else np.zeros_like(black)
    # only screentone (grey texture on the English page) is rebuilt from the source; clean line
    # art such as speed lines upscales well, and pasting it keeps the lines continuous
    tex = cv2.dilate(etex.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # paper or solid ink on the English page (blurred) has no grain either: a white letter face, a
    # black stroke. Only mid greys, screentone on average, are rebuilt
    eg2 = cv2.GaussianBlur(eg, (0, 0), 2.5)
    grey = (eg2 > 45) & (eg2 < 215)
    grey = cv2.morphologyEx(grey.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    keep_en = (hole & plain) | ((alpha > 0.05) & flat) | (hole & ~tex) | (hole & ~grey)
    keep_en &= ~glow  # the glow passes for a bubble's paper: it is rebuilt all the same
    blank_used = np.zeros_like(hole)
    if SY_BLANK and SY_LOCK:
        # The English letterer sometimes clears a caption off a screen and puts the text elsewhere
        # (KB 140 p5). Replace the blank paper only where the surrounding source confirms a screen.
        far = cv2.distanceTransform((~eletter).astype(np.uint8), cv2.DIST_L2, 5) > SY_BLANK_R
        def paper_share(clean, width):
            window = (width, width)
            white = cv2.boxFilter(((tg > 200) & clean).astype(np.float32), -1, window)
            weight = cv2.boxFilter(clean.astype(np.float32), -1, window)
            return white / np.maximum(weight, 1e-3)

        # Sample past the white outlines, which can otherwise make a caption on a screen
        # look like a paper balloon even after its dark strokes are excluded.
        clean = cv2.dilate(sink, np.ones((5, 5), np.uint8)) == 0
        beyond_outline = cv2.dilate(sink, np.ones((17, 17), np.uint8)) == 0
        wpaper = paper_share(beyond_outline, 71)
        blank = (alpha > 0.05) & ~glow & (e3 > 215) & far & (wpaper < 0.9)
        # Away from source lettering, keep the solid shapes bordering the screen.
        caption = sink if src_words is None else src_words.astype(np.uint8)
        caption = cv2.dilate(caption, np.ones((33, 33), np.uint8)) > 0
        blank &= ((t3 > 145) & (t3 < 235)) | caption
        # The wide paper sample can reach across a screen edge. Keep solid white art
        # where the two editions agree on paper locally.
        en_white = cv2.boxFilter((eg > 252).astype(np.float32), -1, (11, 11)) > 0.6
        blank &= ~(en_white & ((t3 >= 235) | (paper_share(clean, 41) >= 0.9)))
        blank = cv2.morphologyEx(blank.astype(np.uint8), cv2.MORPH_OPEN, k3)
        bn, blab, bst, _ = cv2.connectedComponentsWithStats(blank, connectivity=8)
        # The interior has to be blank English paper. Follow its lighter edges as well, where
        # the flat-paper classifier may have detected texture from a neighbouring shape.
        core_count = np.bincount(blab[keep_en & flat], minlength=bn)
        area = bst[:, cv2.CC_STAT_AREA]
        bid = (area >= 400) & (core_count >= 0.5 * area)
        bid[0] = False
        blank = bid[blab]
        if blank.any():
            avoid = blank | ~clean
            blank_screen, blank_used = phase_screens(tg, eg, blank, avoid, blank=True)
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
        # (not text floating on a dot screen: the paper round it is the source letters' own white
        # outline, and the hole is the screen to rebuild, OP 1197 p3)
        if (comp > 0).sum() and glow[y0:y1, x0:x1][comp > 0].mean() > 0.3:
            continue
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
        # in a bubble (flat English area) dark English pixels are its letters, read by Lens or not
        # (a line Lens missed, over the source's own letters, is not "ink on light print"): no
        # donor paints its own lettering over them (OP 1197 p3, "HA HA")
        target &= ~(flat & (cv2.dilate((eb < 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))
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
        if os.environ.get("MT_ED_STATS"):
            # experiment (other editions as model input): of the hole pixels the donors leave,
            # how many does some aligned edition of the same print still cover
            left = hole & ~donor
            cov = np.zeros_like(left)
            for dm, valid in same:
                cov |= valid
            print(f"ED_STATS left {int(left.sum())} covered {int((left & cov).sum())} editions {len(same)} sharp {len(good)}", flush=True)
        if donor.any():
            if CAPTURE is not None:  # benchmarks: real holes with real print (the donor) as truth
                CAPTURE.append(dict(tg=tg.copy(), eg=eg.copy(), hole=hole.copy(), forbid=forbid.copy(),
                                    keep=(letter & ~eletter & (alpha > 0.05)).copy(),
                                    donor=donor.copy(), truth=cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)))
            tg = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hole &= ~donor
            letter &= ~donor
    filled_art = donor
    coarse = np.zeros_like(donor)
    if words is not None and src_words is not None:
        # Keep the measured phase, including its edge against the surrounding print.
        fitted = cv2.dilate(blank_used.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
        th, coarse = fill_caption_grain(
            th, tg, english,
            (hole | letter) & (alpha > 0.05) & ~donor & ~fitted, forbid, glow, screen, dots, words, src_words)
        if coarse.any():
            tg = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hole &= ~coarse
            letter &= ~coarse
            filled_art = donor | coarse
            if os.environ.get("MT_LOCKDBG"):
                print(f"caption grain: {int(coarse.sum())} pixels", flush=True)
    stipple = np.zeros_like(donor)
    if src_words is not None:
        # Stochastic grain can be too connected to register as separate screen dots. Where the
        # English guide still shows that texture, copy clean source grain before the model or
        # the English fallback smooths it out.
        target = (hole | letter) & ~eletter & ~screen & (alpha > 0.05)
        target &= cv2.dilate(src_words.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        th, stipple = fill_stipple(th, tg, eg, target, forbid)
        if stipple.any():
            tg = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hole &= ~stipple
            letter &= ~stipple
            filled_art |= stipple
    blank_used &= ~filled_art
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
    mkeep = letter & ~eletter & (alpha > 0.05) & ~filled_art & ~hole
    mkeep &= cv2.boxFilter((eg > 235).astype(np.float32), -1, (15, 15)) < 0.85
    # never the lettering itself: not in bubbles (flat), not on solid ink or paper (a logo's
    # strokes), not within 6 px of an English letter
    mkeep &= ~flat & ~plain
    mkeep &= ~(cv2.dilate(eletter.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0)
    if SY_MODEL_KEEP and inpainting() and mkeep.any():
        pass
    else:
        mkeep[:] = False
    if not hole.any() and not mkeep.any():
        whole = filled_art.astype(np.float32)
        opaque = (flat_letter & solid) | white_letters
        out = th.copy()
        soft = np.maximum(cv2.GaussianBlur(whole, (0, 0), 1.0), whole)
        if blank_used.any():
            out[blank_used] = blank_screen[blank_used, None]
            soft[blank_used] = 1
            opaque &= ~blank_used
        return (*finish(out, soft, flat_letter, opaque), np.zeros_like(hole))
    # preference per hole, best first by the held-out benchmark: donor art (above), the model, the
    # dot-grid lock / patch rebuild, the English page. Each fill must pass the rebuild checks
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SY_GROW + 1,) * 2)
    ink = (cv2.dilate(sink, grow) > 0) | (cv2.dilate(flat_letter.astype(np.uint8), grow) > 0)
    # (and every stroke of the source's own text round floating text, under the English letters
    # too: a dot-lattice copy must not bring a piece of it back, OP 1197 p3)
    if glow.any():
        strokes = (sdark > 0) & ~speck[slab] & near
        ink |= cv2.dilate(strokes.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    out, bad, took = fill_tiers(th, tg, eg, hole, forbid, ink if os.environ.get("SY_LOCK_INK", "1") == "1" else None,
                                extra=mkeep, patch_first=cv2.dilate(glow.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    # no fill looks like the English art there (hatching or lines the source squares can't
    # continue): the English page is pasted instead
    hole &= ~bad
    flat_letter = (flat_letter | bad) & ~took
    hole |= took
    if os.environ.get("MT_SRCMAP"):
        # donor cyan, model magenta, source squares yellow, phase orange, English blue
        sm = (th * 0.4).astype(np.uint8)
        for msk, col in ((donor, (255, 255, 0)), (stipple | coarse, (0, 255, 255)),
                         (LAST_TIERS.get("model", donor & False), (255, 0, 255)),
                         (LAST_TIERS.get("patch", donor & False), (0, 255, 255)),
                         (LAST_TIERS.get("phase", donor & False), (0, 128, 255)), (bad, (255, 0, 0))):
            sm[msk] = (sm[msk] * 0.4 + np.array(col) * 0.6).astype(np.uint8)
    if SY_EN_RING and bad.any():
        # the English fallback over art, tone-corrected like the model: the upscaled English
        # stipple averages lighter than the source print, so each spot takes the offset measured
        # in a ring of untouched print round it (blurred, so shapes and edges stay the English ones)
        b8 = bad.astype(np.uint8)
        rf = ((cv2.dilate(b8, np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(b8, np.ones((9, 9), np.uint8)) > 0)
              & (alpha <= 0.02) & ~hole & ~filled_art).astype(np.float32)
        if rf.sum() > 200:
            diff = np.clip(cv2.GaussianBlur(tg, (0, 0), 4) - cv2.GaussianBlur(eg, (0, 0), 4), -60, 60)
            w = cv2.GaussianBlur(rf, (0, 0), SY_EN_RING)
            bias = np.where(w > 1e-3, cv2.GaussianBlur(diff * rf, (0, 0), SY_EN_RING) / np.maximum(w, 1e-3), 0)
            out[bad] = np.clip(en_c[bad].astype(np.float32) + bias[bad][:, None], 0, 255).astype(np.uint8)
            flat_letter &= ~bad
            hole |= bad
    hole |= filled_art
    marks = np.zeros_like(hole)
    if SY_LOCK and RW_ON:
        # a row of marks the old lettering cut across (rivets on a beam, KB 140 p1): the patch fill
        # has one row only, so it copies the marks a fraction of a period off and they break into
        # speckle. Copy each covered mark from the print's own intact marks on the same row.
        rebuilt = (alpha > 0.05) & (np.abs(out.astype(np.int16) - source.astype(np.int16)).max(2) > 0)
        out, marks = lock_marks(out, source, tg, eg, alpha, rebuilt,
                                cv2.dilate(sink, np.ones((9, 9), np.uint8)) == 0)
        if marks.any():
            hole |= marks
            flat_letter &= ~marks
            if os.environ.get("MT_LOCKDBG"):
                print(f"row marks: {int(marks.sum())} pixels", flush=True)
    if SY_RESTYLE and glow.any():
        out, hole, flat_letter = restyle_screen_text(out, tg, eg, en_c, hole, flat_letter, glow, screen, near,
                                                     eletter, forbid, sdark, speck[slab], src_words, words)
    caption_edges = None
    caption_outline = None
    if SY_RESTYLE and donors and words is not None and coarse.any():
        caption, caption_edges, caption_outline = repair_caption_texture(
            out, source, english, (alpha > 0.05) | hole, blank_used | donor,
            forbid, coarse, words, dots, donors)
        hole |= caption
        flat_letter &= ~caption
        if os.environ.get("MT_LOCKDBG") and caption.any():
            print(f"caption texture: {int(caption.sum())} pixels", flush=True)
        if os.environ.get("MT_SRCMAP"):
            sm[caption] = (sm[caption] * 0.4 + np.array([255, 255, 0]) * 0.6).astype(np.uint8)
    if os.environ.get("MT_SRCMAP"):
        sm[balloon_paper] = (sm[balloon_paper] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
        cv2.imwrite(os.environ["MT_SRCMAP"], sm)
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)
    opaque = (flat_letter & solid) | white_letters
    if caption_edges is not None:
        # The texture rebuild owns the surrounding art, while the confirmed
        # lettering edge must remain the English scan's actual antialiasing.
        out[caption_edges] = en_c[caption_edges]
        opaque |= caption_edges
    if caption_outline is not None:
        out[caption_outline] = 255
        opaque |= caption_outline
    if blank_used.any():
        # Apply accepted pixels at full weight without changing the surrounding paste feather.
        out[blank_used] = blank_screen[blank_used, None]
        soft[blank_used] = 1
        opaque &= ~blank_used
    # `marks`: the row of marks rebuilt from the print's own, which the display-line pass must not
    # paint over (it redraws the art round a wide title from another edition)
    res = finish(out, np.maximum(soft, hole.astype(np.float32)), flat_letter, opaque)
    # A screen fill must not cross a solid rule into paper: the English page's own rule sits a
    # pixel or two off the source's, so a copied screen would paint dots past the rule onto the
    # paper below it (KB 139 p0's credits band, under its top border, where the English edition's
    # border lies two pixels lower). Where the print's rule borders open paper that the English
    # page prints light too, keep the print's own paper and the rule's antialiased edge; the hole
    # still keeps the English paste off them. Never inside the source's own lettering, whose white
    # outline or fill the rebuild must cover.
    sg = sg_orig
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    near_sink = cv2.dilate(sink.astype(np.uint8), ell(12)) > 0
    # (a rule is a long thin stroke: black art is thick, and no letter's outline runs this straight)
    ink = (tg < 110).astype(np.uint8)
    hr = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 121), np.uint8))
    hr &= 1 - cv2.morphologyEx(hr, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
    vr = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((121, 1), np.uint8))
    vr &= 1 - cv2.morphologyEx(vr, cv2.MORPH_OPEN, np.ones((1, 9), np.uint8))
    rule = (hr | vr).astype(np.uint8)
    edge = cv2.dilate(rule, np.ones((3, 3), np.uint8)) > 0
    near_rule = cv2.dilate(rule, ell(9)) > 0
    # (the source's own white lettering sits by thin ink too, but Lens read the line it belongs
    # to; where it did not, its white fill is a small island in the black art, not open paper)
    near_src = cv2.dilate(src_words.astype(np.uint8), ell(12)) > 0 if src_words is not None else hole & False
    nw, wl, wst, _ = cv2.connectedComponentsWithStats((sg >= 235).astype(np.uint8))
    open_white = wst[:, cv2.CC_STAT_AREA] >= 4000
    open_white[0] = False
    open_white = open_white[wl]
    # (the paper the rule borders is light in the English page too; black art with a white effect's
    # lettering is not, so a white glyph's rim inside it is not kept)
    en_light = cv2.dilate((eg >= 235).astype(np.uint8), np.ones((13, 3), np.uint8)) > 0
    keep = hole & ~near_sink & ~near_src & en_light & ((near_rule & open_white) | (edge & (sg >= 150)))
    res[0][keep] = source[keep]
    # A rebuild that runs into a large solid black shape keeps the English page's soft rim or the
    # model's grey ramp for it, and the shape's edge reads as a grey smudge (KB 140 p5: the hair
    # beside the caption's last lines). Such a shape is art, not lettering: it is big and runs on
    # outside the lettering mask (a display glyph is big but lies inside it), so carry the print's
    # own black into the rebuilt area wherever it covers the shape, and the screen dots right
    # beside it, so the edge stays crisp.
    dark = (sg < 45).astype(np.uint8)
    nb, blab, bst, _ = cv2.connectedComponentsWithStats(dark)
    art = (bst[:, cv2.CC_STAT_AREA] >= 1500) & (bst[:, cv2.CC_STAT_WIDTH] >= 60) & \
          (bst[:, cv2.CC_STAT_HEIGHT] >= 60)
    # (a display glyph is large and black too, but it is the lettering being replaced: it lies in
    # the mask, while the art round a caption runs on past it)
    outside = np.bincount(blab[dark > 0], weights=(alpha[dark > 0] <= 0.05).astype(np.float32), minlength=nb)
    art &= outside >= 0.4 * np.maximum(bst[:, cv2.CC_STAT_AREA], 1)
    art[0] = False
    art = art[blab] & (dark > 0)
    rebuilt = res[1] > 0
    # (the English paste's feather round the hole is no better a guide there)
    here = rebuilt | ((cv2.dilate(rebuilt.astype(np.uint8), ell(3)) > 0) & (alpha > 0.05))
    # Lettering of either polarity stays: the print's own white letters inside black art (white
    # text on black: an island of light enclosed by dark, far smaller than the paper a shape
    # encloses) and the English page's white letters on its solid black, with the anti-aliased ring
    # round each. Their dark strokes are eletter and sink/src_words already.
    light = (sg >= 200).astype(np.uint8)
    nl, llab, lst, _ = cv2.connectedComponentsWithStats(light, connectivity=8)
    glyph = (lst[:, cv2.CC_STAT_AREA] <= 12000) & (lst[:, cv2.CC_STAT_WIDTH] <= 200) & \
            (lst[:, cv2.CC_STAT_HEIGHT] <= 200)
    glyph[0] = False
    # (only the islands near the rebuilt area: the rest of the page's lettering is not touched)
    near_here = cv2.dilate(here.astype(np.uint8), ell(4)) > 0
    slight = np.zeros((H, W), bool)
    for c in np.unique(llab[near_here & (light > 0)]):
        if c == 0 or not glyph[c]:
            continue
        x, y, w, h, _ = lst[c]
        y0, y1, x0, x1 = max(0, y - 6), min(H, y + h + 6), max(0, x - 6), min(W, x + w + 6)
        comp = llab[y0:y1, x0:x1] == c
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & ~comp
        if ring.sum() and sg[y0:y1, x0:x1][ring].mean() < 90:
            slight[y0:y1, x0:x1] |= comp
    elight = white_letters | (black & (eg > 215))
    letter_away = cv2.dilate((slight | elight).astype(np.uint8), ell(3)) > 0
    # (the English letters keep their place over the shape, white rim included)
    pick = here & art & (sg <= 20) & ~eletter & ~letter_away
    band = here & ~art & ~eletter & ~letter_away & (cv2.dilate(art.astype(np.uint8), ell(SY_EDGE)) > 0) & screen
    # (a dark screen dot is a speck; a lettering stroke is not, and a caption's box is not either)
    band &= (dots > 0) | (sg > 90)
    edge_away = cv2.dilate(sink.astype(np.uint8), ell(2)) > 0
    if src_words is not None:
        edge_away |= cv2.dilate(src_words.astype(np.uint8), ell(2)) > 0
    band &= ~edge_away
    pick |= band
    res[0][pick] = source[pick]
    res[1][pick] = 1
    res[2][pick] = False
    res[3][pick] = False
    return (*res, marks)


def restyle_screen_text(out, tg, eg, en_c, hole, flat_letter, glow, screen, near, eletter, forbid, sdark,
                        specks, src_words, words):
    """English text floating on a regular dot screen, redrawn in the source letterer's style: the
    English page's own white outline is uneven and its upscaled dots round the letters are soft,
    which reads as white blotches next to the crisp source print (OP 1197 p3). Here only the
    English letters' ink is kept, an even white outline SY_RING px wide is drawn round it, and
    every other pixel near the text is the fitted dot screen (`phase_screens`). Art strokes the
    source prints there keep the fill they had. Spots where the screen fit fails are left as they
    were. Returns (out, hole, flat_letter)."""
    H, W = hole.shape
    eo = cv2.cvtColor(en_c, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g8 = glow.astype(np.uint8)
    zone = (cv2.dilate(g8, np.ones((31, 31), np.uint8)) > 0) & near & screen
    if zone.sum() < 2000:
        return out, hole, flat_letter
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    ink = (eo < 150) & (cv2.dilate(eletter.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & zone
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    if words is None:
        return out, hole, flat_letter
    # only the letters Lens read: an art edge or a panel border that differs between the editions
    # is English-only ink too, and must not get a white outline (KB 140 p12)
    # (a whole ink shape inside a text box: a dark rock edge reaching into one is not a letter)
    inw = cv2.dilate(words.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    inside = np.bincount(lab_[ink & inw], minlength=n_) >= 0.95 * st_[:, 4]
    # (nor a stroke the source prints too: a piece of a panel border the editions place a pixel
    # apart reads as English-only ink, KB 140 p12)
    stroke = (sdark > 0) & ~specks
    if src_words is not None:
        stroke &= ~(cv2.dilate(src_words.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    stroke = cv2.dilate(stroke.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    on_stroke = np.bincount(lab_[ink & stroke], minlength=n_) > 0.3 * st_[:, 4]
    ink = ((st_[:, 4] >= 12) & inside & ~on_stroke)[lab_] & (lab_ > 0)
    if ink.sum() < 200:
        return out, hole, flat_letter
    ring = (cv2.dilate(ink.astype(np.uint8), ell(SY_RING)) > 0) & ~ink
    edge = (cv2.dilate(ink.astype(np.uint8), ell(1)) > 0) & ~ink  # the letters' antialiased rim
    # source art strokes (not its dots, not its lettering) keep their current fill
    art = (sdark > 0) & ~specks
    if src_words is not None:
        art &= ~(cv2.dilate(src_words.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    art = cv2.dilate(art.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    bg = zone & ~(cv2.dilate(ink.astype(np.uint8), ell(SY_RING + 1)) > 0) & ~art
    bg &= cv2.GaussianBlur(tg, (0, 0), 3) < 230  # no dots drawn on the source's own paper
    avoid = forbid | hole | ring | ink | art
    scr = out[..., 0].astype(np.float32)
    done = np.zeros_like(hole)
    T_ = 320  # phase_screens takes regions up to 384 px across: the zone goes in tiles
    for y in range(0, H, T_):
        for x in range(0, W, T_):
            tt = np.zeros_like(bg)
            tt[y:y + T_, x:x + T_] = bg[y:y + T_, x:x + T_]
            if tt.sum() < 200:
                continue
            sc, used = phase_screens(tg, eg, tt, avoid)
            scr[used] = sc[used]
            done |= used
    # restyle a text block only where the screen round it was rebuilt nearly whole
    n, lab, st, _ = cv2.connectedComponentsWithStats(zone.astype(np.uint8), connectivity=8)
    bgc = np.bincount(lab[bg], minlength=n)
    dnc = np.bincount(lab[done & bg], minlength=n)
    okc = (dnc >= 0.9 * np.maximum(bgc, 1)) & (bgc > 0)
    okc[0] = False
    zok = okc[lab]
    if not zok.any():
        return out, hole, flat_letter
    res = out.copy()
    put = zok & done
    res[put] = np.clip(scr[put], 0, 255).astype(np.uint8)[:, None]
    res[zok & ring] = 255
    # the letters as clean ink on the white outline: coverage from the English grey (its own
    # rim is uneven grey), ink at the English letters' own darkness
    lt = zok & (ink | edge)
    lvl = float(np.median(eo[ink & zok])) if (ink & zok).any() else 30.0
    cov = np.clip((225 - eo[lt]) / max(225 - lvl - 40, 1), 0, 1)
    res[lt] = np.rint(255 - cov * (255 - lvl)).astype(np.uint8)[:, None]
    set_ = zok & (put | ring | ink)
    out = res
    hole = hole | set_
    flat_letter = flat_letter & ~set_
    if os.environ.get("MT_LOCKDBG"):
        print(f"restyle: zone {int(zone.sum())} ok {int(zok.sum())} screen {int(put.sum())} ink {int((zok & ink).sum())}", flush=True)
    return out, hole, flat_letter


# Words a Latin source edition may print alone outside a bubble that are dialogue, not a sound effect
_COMMON = set("""NAO NÃO SIM O A OS AS E É UM UMA QUE EU ELE ELA ELES NOS NÓS VOCE VOCÊ TU DE DO DA EM NO NA
OI AH OH EH HEIN QUÊ QUE O QUÊ POR PORQUE COMO ONDE QUEM QUANDO ISSO ISTO AQUI ALI LÁ JÁ MAS SE AGORA LOKI
LE LA LES DU DES ET EST OUI NON QUOI EL LOS LAS SÍ NO QUÉ Y YA""".split())

# A source label that has a different English line at the same spot is usually a
# translated shout or narration when the English side uses ordinary sentence
# vocabulary. Effect words such as CLANG, FWOOH and CHING remain eligible for
# the retained-effect path.
_COMMON_EN_DIALOGUE = set("""A AN AND ARE BE BEEN BUT CAN CANNOT COULD DID DO DOES
DON'T FOR GET GOT HAVE HE HER HIM HIS I I'LL I'M I'VE IF IN IS IT JUST LET ME MY
NO NOT OF OH ON ONLY OR OUR OUT PLEASE SO THAT THE THEIR THEM THERE THESE THINK
THIS TO TOO UP US WAS WE WERE WHAT WHEN WHERE WHICH WHO WHY WILL WITH YOU YOUR
MOVE STAY STOP WAIT KNOW NEED MUST SHOULD MASTER NOW SORRY THANKS PLEASE""".split())


def _likely_english_dialogue(text):
    """Whether an aligned English OCR line supplies sentence evidence."""
    if _kana_misread(text):
        return False
    words = re.findall(r"[A-Z]+(?:['’][A-Z]+)?", text.upper())
    if len(words) >= 2 and not _repeated_sfx(text) and " " in _label_tok(text):
        return True
    return bool(words) and words[0] in _COMMON_EN_DIALOGUE


def keep_source_sfx(title=None, lang=None):
    """Use Kagurabachi's Portuguese redraws. Preserve the standalone opt-in."""
    return (title, lang) == (100274, "pt") or os.environ.get("MT_KEEP_SFX") == "1"


def _load_names(path):
    """Ability and attack names a series letters in display style (one per line, # comments):
    a source line that is only that name keeps the source's lettering at any size."""
    try:
        txt = Path(path).read_text(encoding="utf-8") if path else ""
    except OSError:
        return set()
    return {re.sub(r"[^A-Z]", "", l.split("#")[0].upper()) for l in txt.splitlines()} - {""}


KEEP_NAMES = _load_names(os.environ.get("MT_KEEP_NAMES"))


def _only_name(text):
    """The line is a listed name and nothing else ("MIMOSA.", "\"COLLIER\"!!"), not a sentence
    that mentions it ("I'LL USE MIMOSA")."""
    # (asked about, "MIMOSA?", it is dialogue)
    return bool(KEEP_NAMES) and "?" not in text and re.sub(r"[^A-Z]", "", text.upper()) in KEEP_NAMES


def _same_word(a, b):
    """Two editions' spellings of one sound ("BAAM" / "BAM", "GYAAH" / "GYAA")."""
    a, b = re.sub(r"[^A-Z]", "", a.upper()), re.sub(r"[^A-Z]", "", b.upper())
    return len(a) >= 3 and len(b) >= 3 and a[0] == b[0] and difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def _label_tok(text):
    """A Lens line's letters for the label tests, less a stray trailing letter Lens reads off
    the art beside a label ("DOOM A"); a real word ("I") stays."""
    tok = re.sub(r"[^A-Za-z ]", "", text).strip()
    return re.sub(r"(?<=[A-Za-z]{3}) [A-HJ-Za-hj-z]$", "", tok)


def _repeated_sfx(text):
    # The repeated sound, allowing Lens to join words or truncate the final one.
    if re.search(r'[?,;:"“”«»]|(?<!\.)\.\s*$', text):
        return None
    tok = re.sub(r"[^A-Z ]", "", text.upper()).strip()
    match = re.fullmatch(r"([A-Z]{3,}?)(?: *\1)+(?: ([A-Z]{1,2}))?", tok)
    if match and match[1] not in _COMMON and match[1].startswith(match[2] or ""):
        return match[1]


def _kana_misread(text):
    """English lettering is all capitals: a short line with lower-case letters ("to!!" for カ!!)
    is Lens reading the Japanese effect beside a label."""
    t = re.sub(r"[^A-Za-z]", "", text)
    return bool(t) and len(t) <= 3 and bool(re.search(r"[a-z]", t))


def _piece(a, b):
    """One Lens read of a word, the other its part or its longer read ("GTONK" / "GTON",
    "URGLRRP!" / "HURGLRRP!"): the same word boxed twice, not a line above or below it."""
    la = re.sub(r"[^A-Z]", "", a.upper())
    lb = re.sub(r"[^A-Z]", "", b.upper())
    return la != lb and min(len(la), len(lb)) >= 2 and (la in lb or lb in la)


def _pt_label(text):
    """A source line drawn as a small sound-effect label: one uncommon word, or that one word
    said twice ("BRUK BRUK"), of three to six capital letters and no sentence punctuation but a
    closing "!" or "...". Dialogue is mixed case, runs to more words or ends in a comma."""
    core = re.sub(r"(?:!+|\.{2,})\s*$", "", text.strip()).strip()
    if not core or re.search(r"[^A-Za-zÀ-ÿ ]", core):
        return None
    toks = core.split()
    if not toks or len(toks) > 2 or (len(toks) == 2 and toks[0] != toks[1]):
        return None
    if any(not re.fullmatch(r"[A-ZÀ-Þ]{3,6}", t) for t in toks) or any(t in _COMMON for t in toks):
        return None
    return toks[0]


def _en_label_word(text):
    """One row of an English label: capital words, no sentence punctuation but a closing "." or
    "!", every word of two or more letters (a lone glyph beside it is a misread of the art)."""
    core = re.sub(r"[.!]\s*$", "", text.strip()).strip()
    if not core or re.search(r"[^A-Z0-9'’\- ]", core):
        return False
    toks = core.split()
    return bool(toks) and all(len(re.sub(r"[^A-Z0-9]", "", t)) >= 2 and t.upper() == t for t in toks)


def en_src_boxes(words, Wfs):
    """Every English Lens line in source px as a box: (cx, cy, w, h, text) each."""
    out = []
    for ws, Wf in zip(words or [], Wfs):
        if not ws:
            continue
        inv = cv2.invertAffineTransform(Wf)
        sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
        for w in ws:
            cx, cy = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
            out.append((float(cx), float(cy), float(w["w"] * sc), float(w["h"] * sc), w["text"]))
    return out


def en_label_groups(en_boxes):
    """English OCR lines as label groups in source px: words stacked one or two rows ("RIIIP." /
    "THROB" beside a kept "BRUK BRUK", "SHING" by "CHAK"), every word capital with no sentence
    punctuation but a closing "." or "!". A row of a longer paragraph ("YEP" over "GOTTA KILL")
    is dialogue, not a label. Returns [(x0, y0, x1, y1), ...]."""
    ws = [b for b in en_boxes or [] if _en_label_word(b[4])]
    if not ws:
        return []
    box = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, h) for cx, cy, w, h, _ in ws]
    par = list(range(len(ws)))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for a in range(len(ws)):
        for b in range(a + 1, len(ws)):
            A, B = box[a], box[b]
            ha, hb = A[4], B[4]
            if not 0.6 * max(ha, hb) < min(ha, hb) < 1.7 * max(ha, hb):
                continue
            dy = abs((A[1] + A[3]) / 2 - (B[1] + B[3]) / 2)
            ov = min(A[2], B[2]) - max(A[0], B[0])
            # (a label's rows sit one under the other on the same column)
            if 0.5 * max(ha, hb) < dy < 2.6 * max(ha, hb) and ov > 0.3 * min(A[2] - A[0], B[2] - B[0]):
                par[root(a)] = root(b)
    groups = {}
    for i, b in enumerate(box):
        groups.setdefault(root(i), []).append(b)
    out = []
    for g in groups.values():
        ys = [(b[1] + b[3]) / 2 for b in g]
        rows, row_y, row_h = 0, -1e9, 0
        for y, b in sorted(zip(ys, g)):
            if rows == 0 or abs(y - row_y) > 0.6 * max(row_h, b[4]):
                rows, row_y = rows + 1, y
            row_h = b[4]
        if rows <= 2:
            out.append((min(b[0] for b in g), min(b[1] for b in g),
                        max(b[2] for b in g), max(b[3] for b in g)))
    return out


def kana_clusters(th_gray, en_src, src_words, en_boxes):
    """Clusters of small ink strokes neither edition's OCR reads: the Japanese sound effect both
    labels sit beside (ギギ/ポポ by "BRUK BRUK" and "RIIIIP." / "THROB", チャッ by "CHAK" and
    "SHING"). The Portuguese edition can erase its copy (CHAK over the kana), so the English page's
    ink counts too. Only glyph-like strokes on light paper, grouped a stroke-gap apart, are a
    cluster. Returns [(x0, y0, x1, y1), ...] in source px."""
    H, W = th_gray.shape
    lettered = np.zeros((H, W), np.uint8)

    def fill(box):
        cv2.fillPoly(lettered, [box.astype(np.int32)], 1)
    for b in src_words or []:
        pad = 0.2 * min(b["w"], b["h"])
        fill(cv2.boxPoints(((b["x"] + b["w"] / 2, b["y"] + b["h"] / 2),
                            (b["w"] + 2 * pad, b["h"] + 2 * pad), np.degrees(b.get("r", 0)))))
    for cx, cy, w, h, _ in en_boxes or []:
        pad = 0.2 * min(w, h)
        fill(cv2.boxPoints(((cx, cy), (w + 2 * pad, h + 2 * pad), 0.0)))
    src_ink = (th_gray < 100).astype(np.uint8)
    # (the English page is a smaller scan: its strokes are thin and broken after warping)
    en_ink = cv2.morphologyEx((en_src < 170).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    en_only = en_ink & (1 - cv2.dilate(src_ink, np.ones((3, 3), np.uint8)))
    blur = cv2.blur(th_gray, (25, 25))
    glyph = []
    for mask in (src_ink & (1 - lettered), en_only & (1 - lettered)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            # (a kana stroke: a small solid mark, not a screen dot or a run of line work)
            if not (18 <= a <= 900 and 3 <= w <= 70 and 3 <= h <= 70):
                continue
            if not (0.15 <= w / h <= 6.0 and 0.12 <= a / (w * h) <= 0.85):
                continue
            # Only this stroke and its four-pixel ring can contribute.
            sl = np.s_[max(0, y-4):y+h+4, max(0, x-4):x+w+4]
            comp = (lab[sl] == i).astype(np.uint8)
            ring = (cv2.dilate(comp, np.ones((9, 9), np.uint8)) > 0) & (comp == 0)
            if ring.sum() and blur[sl][ring].mean() < 130:
                continue
            glyph.append((float(x), float(y), float(w), float(h), int(a)))
    par = list(range(len(glyph)))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for a in range(len(glyph)):
        for b in range(a + 1, len(glyph)):
            A, B = glyph[a], glyph[b]
            dx = max(0.0, max(A[0], B[0]) - min(A[0] + A[2], B[0] + B[2]))
            dy = max(0.0, max(A[1], B[1]) - min(A[1] + A[3], B[1] + B[3]))
            if np.hypot(dx, dy) < 0.5 * max(A[3], B[3]):
                par[root(a)] = root(b)
    groups = {}
    for i, A in enumerate(glyph):
        groups.setdefault(root(i), []).append(A)
    out = []
    for g in groups.values():
        x0, y0 = min(A[0] for A in g), min(A[1] for A in g)
        x1, y1 = max(A[0] + A[2] for A in g), max(A[1] + A[3] for A in g)
        # (a kana cluster is a handful of strokes; a field of screen dots is no cluster)
        if len(g) < 2 or sum(A[4] for A in g) < 80 or x1 - x0 > 120 or y1 - y0 > 120:
            continue
        out.append((x0, y0, x1, y1))
    return out


def _en_lone(en_words):
    """The English page's lone label words: one uncommon word, no sentence punctuation."""
    out = []
    ws = en_words or []
    for w in ws:
        tok = _label_tok(w["text"])
        # a word stacked in a column of lines is dialogue ("NEFELTARI / ...?!")
        stacked = any(o is not w and not _kana_misread(o["text"])
                      and 0.5 * w["h"] < abs((o["y"] + o["h"] / 2) - (w["y"] + w["h"] / 2)) < 2.6 * w["h"]
                      and min(o["x"] + o["w"], w["x"] + w["w"]) - max(o["x"], w["x"]) > 0.3 * min(o["w"], w["w"])
                      for o in ws)
        if (tok and " " not in tok and len(tok) >= 3 and not stacked
                and tok.upper() not in _COMMON | _COMMON_EN_DIALOGUE
                and not re.search(r"\d|[.,?;:-]\s*$", w["text"])):
            out.append(w)
    return out


def en_src_pos(words, Wfs):
    """The English pages' lone label words in source px: (cx, cy, h, text) each."""
    out = []
    for ws, Wf in zip(words or [], Wfs):
        if not ws:
            continue
        inv = cv2.invertAffineTransform(Wf)
        sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
        for w in _en_lone(ws):
            cx, cy = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
            out.append((float(cx), float(cy), w["h"] * sc, w["text"]))
    return out


def en_src_lines(words, Wfs):
    """Every English Lens line in source px: (cx, cy, h, text) each."""
    out = []
    for ws, Wf in zip(words or [], Wfs):
        if not ws:
            continue
        inv = cv2.invertAffineTransform(Wf)
        sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
        for w in ws:
            cx, cy = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
            out.append((float(cx), float(cy), min(w["w"], w["h"]) * sc, w["text"]))
    return out


def _redrawn_effects(gray, english, lines, para, surround, boxes, kana_boxes):
    """Source signs over English kana and small labels on opposite sides of a drawn effect."""
    if english is None:
        return
    labels = [(x, y, w, h, t) for x, y, w, h, t in boxes or ()
              if re.fullmatch(r"[A-Z]{3,9}", t) and t not in _COMMON]
    for i, ln in enumerate(lines):
        if para[i] or ln["stop"] or ln["prose"] or not ln["tok"].isupper():
            continue
        (x, y), (w, h), angle = ln["rect"]
        if w < h or h < 8:
            continue
        # Lens sometimes reads the Japanese sign itself (BANCO TATSUKI).
        # Only use it as evidence when it occupies the source lettering's row.
        japanese = any(abs(ex-x) < w/2 and abs(ey-y) < h/2 and ew > .35*w and .5*h < eh < 2*h
                       for ex, ey, ew, eh, _ in kana_boxes)
        if any(abs(ex-x) < w/2 and abs(ey-y) < h/2 and len(_label_tok(t)) >= 2
               for ex, ey, _, _, t in boxes or ()):
            continue
        if japanese:
            yield i, None
        if not _pt_label(ln["text"]):
            continue
        for ex, ey, ew, eh, t in labels:
            d = np.hypot(ex-x, ey-y)
            if not (.45*h < d < 5*h and .35*h < eh < h and .45*w < ew < 1.8*w):
                continue
            # Labels inside a paragraph are speech, even when OCR reads one word per line.
            if any(abs(ox-ex) < ew/2 and .5*eh < abs(oy-ey) < 2*eh and ot != t
                   and len(_label_tok(ot)) > 1 for ox, oy, _, _, ot in boxes):
                continue
            sl = np.s_[max(0, int(y-h/2)):int(y+h/2), max(0, int(x-w/2)):int(x+w/2)]
            ink = english[sl]
            if not ink.size:
                continue
            # Outlined print on solid black (ZUP) or a tilted replacement for
            # unread kana just above the smaller English label (ESPETA).
            dark = d < 2*h and (ink < 40).mean() > .95 and (gray[sl] > 180).mean() > .1
            tilted = 8 < abs(angle) < 40 and eh < .7*h
            strokes = tilted and abs(x-ex) < .5*w and .8*h < ey-y < 1.6*h and (ink < 145).mean() > .04
            # A large shared impact stroke between two distant labels (FDUM / THUD).
            impact = False
            if tilted and not surround[i] and 3*h < d and (ink > 200).mean() > .75:
                x0, y0 = max(0, int(min(x, ex)-h)), max(0, int(min(y, ey)-h))
                area = np.s_[y0:int(max(y, ey)+h), x0:int(max(x, ex)+h)]
                shared = ((gray[area] < 80) & (english[area] < 100)).astype(np.uint8)
                shared = cv2.morphologyEx(shared, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
                for bx, by, bw, bh, size in cv2.connectedComponentsWithStats(shared)[2][1:]:
                    if size > h*h and bh > 2*h and all(
                            np.hypot(max(0, bx+x0-u, u-bx-x0-bw), max(0, by+y0-v, v-by-y0-bh)) < 2*h
                            for u, v in ((x, y), (ex, ey))):
                        impact = True
                        break
            if (japanese and d < 3*h) or dark or strokes or impact:
                yield i, (ex-ew/2, ey-eh/2, ex+ew/2, ey+eh/2)


def _shared_chant(lines, boxes):
    """A repeated refrain can wrap differently (ZUN SHAKA! twice, then HEY, YO YO!)."""
    chant = set()
    for i, ln in enumerate(lines):
        parts = ln["tok"].upper().split()
        if len(parts) != 2 or any(p in _COMMON for p in parts) or not ln["text"].endswith("!"):
            continue
        (x, y), (w, h), _ = ln["rect"]
        if not any(o["tok"] == ln["tok"] and .6 * h < o["y"] - ln["y"] < 1.5 * h
                   and abs(o["x"] - ln["x"]) < h for o in lines):
            continue
        rows = [(ey, re.sub("[^A-Z]", "", t.upper())) for ex, ey, ew, eh, t in boxes or ()
                if abs(ex - x) < w / 2 and -.5 * h < ey - y < 2.6 * h]
        # Require two distinct rows, not two OCR reads from overlapping tiles.
        ys = [ey for ey, t in rows if t.startswith(parts[1])]
        if not ys or max(ys) - min(ys) < .5 * h:
            continue
        for j, o in enumerate(lines):
            ox, oy = o["rect"][0]
            if abs(ox - x) > w / 2 or not -.4 * h < oy - y < 2.6 * h:
                continue
            tail = re.sub("[^A-Z]", "", o["tok"].upper())
            if o["tok"] == ln["tok"] or (len(tail) >= 5 and any(
                    (a + b).endswith(tail) for ay, a in rows for by, b in rows if by > ay + .4 * h)):
                chant.add(j)
    return chant


def _prose_fragments(lines, flags, para):
    """Reject oversized OCR reads of a caption and short fragments on a tilted sign."""
    prose = [ln for i, ln in enumerate(lines) if not flags[i][0] and
             (ln["multi"] or para[i]) and not ln["repeats"] and not ln["chant"]]
    rejected = set()
    for i, (ln, (effect, _)) in enumerate(zip(lines, flags)):
        if not effect or ln["repeats"] or ln["chant"] or _only_name(ln["text"]):
            continue
        (x, y), (w, h), angle = ln["rect"]
        token = norm_text(ln["tok"])
        for other in prose:
            (ox, oy), (ow, oh), tilt = other["rect"]
            if abs(x-ox) > (w+ow)/2 or abs(y-oy) > max(h, oh):
                continue
            # An overlapping OCR tile joined artwork to the first word of an
            # otherwise ordinary sentence. Require a shared, substantial suffix.
            tail = norm_text(other["tok"].split()[-1]) if other["tok"].split() else ""
            if ln["multi"] and len(tail) >= 4 and token.endswith(tail) and abs(y-oy) < .5*h:
                rejected.add(i)
                break
            # A short OCR fragment on the same slanted baseline or the next
            # row of a placard belongs with its lettering.
            if (other["multi"] and len(token) <= 3 and abs(tilt) >= 5 and abs(angle-tilt) < 8
                    and abs(x-ox) <= .55*ow and .55*oh <= h <= 1.4*oh):
                rejected.add(i)
                break
    # A second tile can end midway through the same caption. It should
    # never reintroduce the rejected line as an isolated effect.
    partial = set()
    for j in rejected:
        other = lines[j]
        (ox, oy), (ow, oh), tilt = other["rect"]
        for i, (ln, (effect, _)) in enumerate(zip(lines, flags)):
            token = norm_text(ln["tok"])
            if not effect or len(token) < 4 or token not in norm_text(other["tok"]):
                continue
            (x, y), (w, h), angle = ln["rect"]
            if abs(x-ox) < ow/2 and abs(y-oy) < oh and abs(angle-tilt) < 8:
                partial.add(i)
    return rejected | partial


def _ordinary_print(line, height, english):
    """A Portuguese sentence ending, small print or publisher strip can look like a label."""
    text = line["text"].strip()
    w, h = line["w"], line["h"]
    x, y = line["x"] + w/2, line["y"] + h/2
    if y > .82 * height and SRC_END.search(text):
        return True
    if re.search(r"[ãõçáéíóúâêôà]", text, re.I) and len(norm_text(text)) >= 5:
        return True
    if min(w, h) < .01 * height and len(norm_text(text)) >= 3:
        # A tiny caption in a document is only an effect with supporting label evidence.
        return not any(abs(ex-x) < 3*h and abs(ey-y) < 3*h and _pt_label(t)
                       for ex, ey, ew, eh, t in english or ())
    return False


def _overlapping_speech(lines, flags, boxes, para, matched, surround):
    """English prose can cross a source display line even where there is no balloon."""
    spoken = []
    for x, y, w, h, text in boxes or ():
        tokens = re.findall(r"[A-Z]+(?:['’][A-Z]+)*", text.upper())
        if not tokens or _kana_misread(text) or _repeated_sfx(text):
            continue
        # A lone sound (THUD!, COUGH, SIGH...) is still a label. Short replies
        # can be a complete balloon even with only an exclamation mark.
        reply = tokens[0] in {"HEY", "WAIT", "YES", "STOP", "WHAT", "WHY", "RIGHT", "OKAY", "SORRY", "THANKS"}
        if len(tokens) == 1 and not reply and not re.search(r"[?,]|(?<!\.)\.\s*$", text):
            continue
        spoken.append((x, y, w, h, tokens, reply))

    translated = set()
    for i, (ln, (keep, _)) in enumerate(zip(lines, flags)):
        if not keep and i not in matched or _only_name(ln["text"]) or ln["chant"] or ln["repeats"]:
            continue
        (x, y), (w, h), angle = ln["rect"]
        if abs(angle) > 30:
            continue
        for ex, ey, ew, eh, tokens, reply in spoken:
            dx, dy = abs(ex - x), abs(ey - y)
            if dx > (w + ew + eh) / 2 or dy > 2.5 * max(h, eh):
                continue
            # A matched word in a longer English sentence (is Cathy, Like
            # Stardust) belongs with its paragraph, even if the rows moved.
            embedded = i in matched and para[i] and len(tokens) > 1 and ln["tok"].upper() in tokens
            if i in matched and not embedded:
                continue
            if not (embedded or reply or para[i] or ln["prose"] or surround[i]):
                continue
            if not embedded and not reply and len(tokens) < 2 and not ln["prose"]:
                continue
            overlap = min(w, ew, (w + ew) / 2 - dx) * max(0, min(h, eh, (h + eh) / 2 - dy))
            if (overlap >= .30 * min(w * h, ew * eh) or (dx <= (ew + eh) / 2 and dy <= eh)
                    or (embedded and dx < ew / 2)
                    or (surround[i] and len(tokens) > 1 and dx < eh and dy < 1.8 * h)):
                translated.add(i)
                break
    # Both rows of a repeated aside must go together (Cof / Cof beside TODAY OFF).
    grown = set(translated)
    # A Lens paragraph is often split into a kept display word and ordinary
    # rows ("O NOME / DELA E / CATHY"). Once one row maps to English speech,
    # erase the neighbouring rows as one source line group.
    for i in list(translated):
        x, y = lines[i]["rect"][0]
        h = min(lines[i]["w"], lines[i]["h"])
        for j, ln in enumerate(lines):
            ox, oy = ln["rect"][0]
            if para[j] and abs(ox - x) < 4 * max(h, min(ln["w"], ln["h"])) and abs(oy - y) < 5 * max(h, min(ln["w"], ln["h"])):
                grown.add(j)
    return grown | {i for i, ln in enumerate(lines) if flags[i][0] and surround[i] and any(
        ln["tok"] == lines[j]["tok"] and np.hypot(*np.subtract(ln["rect"][0], lines[j]["rect"][0]))
        < 1.6 * ln["h"] for j in grown)}


def _translated_speech(lines, flags, paper_labels, english, labels, shapes):
    """Source lines mistaken for effects on paper that the English edition letters as speech."""
    H, W = labels.shape
    by_paper = {}
    for x, y, h, text in english or []:
        if not LATIN.search(text) or _kana_misread(text):
            continue
        x0, x1 = max(0, int(x - 1.5 * h)), min(W, int(x + 1.5 * h) + 1)
        y0, y1 = max(0, int(y - 0.75 * h)), min(H, int(y + 0.75 * h) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        sample = labels[y0:y1, x0:x1]
        ids, counts = np.unique(sample, return_counts=True)
        hit = ids[(ids > 0) & (counts > 0.45 * sample.size)]
        if len(hit) == 1:
            by_paper.setdefault(hit[0], []).append((x, y, h, text))
    translated = set()
    for i, (ln, (keep, _), label) in enumerate(zip(lines, flags, paper_labels)):
        if not keep or label not in by_paper or _only_name(ln["text"]) or ln["chant"] or ln["repeats"]:
            continue
        (x, y), (w, h), angle = ln["rect"]
        if abs(angle) > 15:
            continue
        near = [(ey, eh, t) for ex, ey, eh, t in by_paper[label]
                if abs(ex - x) < max(0.35 * w, 0.8 * eh) and abs(ey - y) < 2.3 * max(h, eh)]
        if not near or any(norm_text(t) == norm_text(ln["text"]) for _, _, t in near):
            continue
        # Brush dialogue can be far taller than the English print (ESPERA! over WAIT! / CALM / DOWN...).
        # Require consecutive English rows at their own line spacing (a logo and chapter subtitle
        # can sit on the same white region).
        row_y, row_height = float("-inf"), 0
        distinct = set()
        for ey, eh, t in sorted(near):
            gap = ey - row_y
            if gap <= 0.65 * eh:
                continue
            if gap > 1.8 * max(eh, row_height):
                distinct.clear()
            row_y, row_height = ey, eh
            distinct.add(norm_text(t))
            if len(distinct) >= 3:
                break
        if len(distinct) >= 3:
            translated.add(i)
            continue
        # On a diagram a short label can be isolated between two columns of
        # explanatory text. Require a matching position and size in English,
        # plus prose on both sides on the very same connected paper.
        if any(abs(ey - y) < 0.35 * h and 0.7 * h < eh < 1.4 * h
               and re.fullmatch(r"[A-Z]{4,}", t) for ey, eh, t in near):
            sides = {np.sign(ex - x) for ex, ey, eh, t in by_paper[label]
                     if w < abs(ex - x) < 10 * h and abs(ey - y) < 4 * h
                     and 0.5 * h < eh < 1.5 * h and re.search(r"[a-z]{2,} [a-z]{2,}", t)}
            if len(sides) == 2:
                translated.add(i)
                continue
        # A single punctuated English response inside a closed balloon also settles it (POIS / YES.).
        px, py, pw, ph, _ = shapes[label]
        if px > 0 and py > 0 and px + pw < W and py + ph < H and any(
                re.search(r"[A-Za-z][.?]\s*$", t) and abs(ey - y) < 0.8 * max(h, eh)
                for ey, eh, t in near):
            translated.add(i)
    return translated


# Short eating sounds often straddle a balloon rim. Require the matching
# English sound nearby, since a dictionary hit alone is not ownership.
_PT_SOUNDS = {"nhac": {"nom", "chomp", "munch"}, "glup": {"ulp", "gulp", "glug"},
              "gole": {"gulp", "glug"}, "croc": {"crunch", "crack"},
              "paf": {"pat", "pow", "wham"}, "vup": {"fwp", "swish", "whoosh"}}


def paired_sounds(lines, boxes):
    for line in lines or ():
        token = norm_text(line["text"])
        if token not in _PT_SOUNDS or not line["text"].isupper() or line["text"].endswith(("?", ".")):
            continue
        w, h = line["w"], line["h"]
        cx, cy = line["x"]+w/2, line["y"]+h/2
        for x, y, a, b, label in boxes or ():
            if (norm_text(label) in _PT_SOUNDS[token] and not label.endswith("?")
                    and .25*h < b < 1.6*h and abs(cx-x) < .9*max(w,a) and abs(cy-y) < 2.15*h):
                yield line, (x, y, a, b, label)


def restore_sound_rims(out, source, guide, lines, boxes):
    """Keep the balloon perimeter around a repeated translated sound.

    English may put the second occurrence on a different side of the
    balloon. Preserve the central reply, including its first and last glyph.
    """
    pairs = list(paired_sounds(lines, boxes))
    count = 0
    for line, (_, _, _, _, label) in pairs:
        h, w = line['h'], line['w']
        cx, cy = line['x']+w/2, line['y']+h/2
        if not any(norm_text(other[4]) == norm_text(label) and
                   h < np.hypot(other[0]-cx, other[1]-cy) < 5*h for other in boxes):
            continue
        for x, y, a, b, reply in boxes:
            if not (re.fullmatch(r"[A-Z]{3,9}[.!]", reply) and .5*h < b < 1.6*h
                    and .65*a < abs(x-cx) < 1.25*a and abs(y-cy) < 2*h):
                continue
            if not any(abs(t['x']+t['w']/2-x) < .2*a and abs(t['y']+t['h']/2-y) < .6*b
                       and len(norm_text(t['text'])) >= 3 and norm_text(t['text']) != norm_text(line['text'])
                       for t in lines):
                continue
            # A single reply only. A neighbouring line or second balloon
            # in the restoration area makes ownership ambiguous.
            left, right = max(0, round(cx-w)), round(cx+w)
            top, bottom = max(0, round(cy-2.5*h)), round(cy+2.7*h)
            if any(left < u < right and top < v < bottom and
                   norm_text(t) not in norm_text(reply+label) and
                   not any(norm_text(name) == norm_text(label) and abs(u-p) < .3*width
                           and abs(v-q) < .4*height for p,q,width,height,name in boxes)
                   for u,v,_,_,t in boxes):
                continue
            sl = np.s_[top:bottom,left:right]
            yy, xx = np.ogrid[top:top+len(out[sl]),left:left+out[sl].shape[1]]
            inside = (np.abs(xx-x) <= .55*a) & (np.abs(yy-y) <= .66*b)
            # Never restore a source word or its trailing dots inside the
            # translated balloon. Only touch the rim on the label side.
            rim = (np.abs(xx-x) > .58*a) | (np.abs(yy-y) > 1.15*b)
            rim &= (np.abs(xx-x) > .42*a) | ((np.abs(xx-x) > .31*a) & (yy > y+1.15*b))
            out[sl][rim] = source[sl][rim]
            # A retained label's margin can suppress one edge of the reply.
            paper = (source[sl][...,0] > 225) & inside
            ink = (guide[sl][...,0] < 165) & (out[sl][...,0] > 175) & paper
            repair = (cv2.dilate(ink.astype(np.uint8), np.ones((3,3),np.uint8)) > 0) & paper
            out[sl][repair] = guide[sl][repair]
            count += 1
            break
    return count


def caption_consensus(lines, flags, paragraphs):
    """Reject a fused single-word effect read outvoted by co-located prose."""
    candidates = [(ln, effect, para) for ln, (effect, _), para in zip(lines, flags, paragraphs)]
    for i, (line, effect, _) in enumerate(candidates):
        token = line["tok"]
        if (not effect or line["multi"] or len(token) < 5 or _only_name(token)
                or _repeated_sfx(token) or abs(line["angle"]) > 12):
            continue
        x, y = line["rect"][0]
        votes = {}
        competing = 0
        for other, is_effect, para in candidates:
            u, v = other["rect"][0]
            if (abs(u-x) > .12 * line["w"] or abs(v-y) > .15 * line["h"]
                    or abs(line["angle"] - other["angle"]) > 6
                    or not .8 * line["w"] <= other["w"] <= 1.2 * line["w"]
                    or not .8 * line["h"] <= other["h"] <= 1.2 * line["h"]):
                continue
            if is_effect:
                competing += 1
            elif para and other["multi"] and not _repeated_sfx(other["text"]):
                phrase = other["tok"].upper()
                if _same_word(token, phrase):
                    votes.setdefault(phrase, set()).add((other["x"], other["y"], other["w"], other["h"]))
        if any(len(boxes) >= 2 and len(boxes) > competing for boxes in votes.values()):
            yield i


def sfx_keep(th_gray, src_words, en_words=None, en_pos=None, en_lines=None, *, kana_boxes=(),
             en_boxes=None, en_src=None, want_speech=False, want_source_balloon=False,
             want_repeated_labels=False, want_caption=False, want_paired=False):
    """Full-res mask of the source edition's own translated sound effects (MT_KEEP_SFX=1).

    A Lens line on the source page is a sound effect when it is one word that is not common
    dialogue, is not part of a paragraph (no multi-word line just above or below it), and is either
    drawn much larger than the page's dialogue lettering or sits on art (little plain paper or
    solid ink round it). Those stay as printed; the English
    page's own sound effect at that spot is not pasted. Returns (keep, text, core) masks: text is
    the source's dialogue lines, which never get kept; core the kept lines without their margin.
    want_speech appends English-selected balloon interiors. want_source_balloon appends
    source-selected balloon interiors. want_repeated_labels appends the English repeated
    sounds paired with kept source lines. want_caption appends dialogue-sized source lines.
    want_paired appends the English label groups paired with a kept source label through their
    common Japanese effect (en_boxes: every English OCR line in source px, en_src: the English
    page's grey levels in source px; both from en_src_boxes and a warp of the English page).
    """
    H, W = th_gray.shape
    keep = np.zeros((H, W), np.uint8)
    text = np.zeros((H, W), np.uint8)
    core = np.zeros((H, W), np.uint8)  # the kept lines' own boxes, without the margin
    speech = np.zeros((H, W), np.uint8)
    source_balloon = np.zeros((H, W), np.uint8)
    repeated_labels = set()
    paired = []
    caption = np.zeros_like(core) if want_caption else None

    def result():
        # A duplicate OCR read can classify a second read of a kept source effect as
        # dialogue. The effect's own core remains authoritative in that overlap.
        masks = ((keep > 0) & ((text == 0) | (core > 0)), text > 0, (core > 0) & ((text == 0) | (core > 0)))
        if want_speech:
            masks += (speech > 0,)
        if want_source_balloon:
            masks += (source_balloon > 0,)
        if want_repeated_labels:
            masks += (repeated_labels,)
        if want_caption:
            masks += (caption > 0,)
        if want_paired:
            masks += (paired,)
        return masks

    if not src_words:
        return result()
    paper = cv2.erode((th_gray > 215).astype(np.uint8), np.ones((5, 5), np.uint8))
    ink = cv2.erode((th_gray < 40).astype(np.uint8), np.ones((5, 5), np.uint8))
    lines = []
    for b in src_words:
        tok = re.sub(r"[^A-Za-zÀ-ÿ ]", "", b["text"]).strip()
        rect = ((b["x"] + b["w"] / 2, b["y"] + b["h"] / 2), (b["w"], b["h"]), float(np.degrees(b.get("r", 0))))
        lines.append(dict(rect=rect, angle=rect[2], tok=tok, text=b["text"], multi=len(tok.split()) > 1, x=b["x"], y=b["y"], w=b["w"], h=b["h"],
                          # a sentence's punctuation ("MIMOSA."): dialogue, whatever its size
                          # (and a question or a quote anywhere: "HÃ...?!!", an attack's name
                          # called out in quotes, "ESCUDO"; no effect asks or quotes)
                          stop=bool(re.search(r"(?<!\.)\.\s*$|[,?;:]\s*$|[?\"“”«»]", b["text"]))))
    # dialogue lettering is one size per page: a sound effect is drawn much larger
    hs = [min(ln["w"], ln["h"]) for ln in lines if ln["multi"]]
    # (a page with no dialogue lines: about 1.6x the usual line height, ~1.1% of the page)
    tall = 1.6 * float(np.median(hs)) if hs else 0.018 * H
    # a word repeated down its own column is a laugh or cry ("WA / HA / HA / HA" on OP 1198 p4),
    # never a paragraph's line, even beside one
    # (a pure function of the page's lines, asked ~n^3 times by grow() below: memoized)
    letters = {id(o): re.sub(r"[^A-Z]", "", o["tok"].upper()) for o in lines}
    laugh_memo = {}

    def laugh(ln, top=True):
        k = (id(ln), top)
        if k not in laugh_memo:
            laugh_memo[k] = _laugh(ln, top)
        return laugh_memo[k]

    def _laugh(ln, top):
        hl = min(ln["w"], ln["h"])
        cx, cy = ln["x"] + ln["w"] / 2, ln["y"] + ln["h"] / 2
        # (and the word it starts with, "WA" over the "HA"s)
        if top and not ln["multi"] and any(
                o is not ln and laugh(o, False) and 0.6 * hl < min(o["w"], o["h"]) < 1.4 * hl
                and 0.5 * hl < abs(o["y"] + o["h"] / 2 - cy) < 1.8 * hl and abs(o["x"] + o["w"] / 2 - cx) < 2 * hl
                for o in lines):
            return True
        return not ln["multi"] and any(
            o is not ln and letters[id(o)] == letters[id(ln)]
            and 0.5 * hl < abs(o["y"] + o["h"] / 2 - cy) < 5 * hl and abs(o["x"] + o["w"] / 2 - cx) < 3 * hl
            for o in lines)
    # paragraphs: a one-word line next to a multi-word or common-word line belongs to it
    def grow(para):
      for _ in range(4):
        for i, ln in enumerate(lines):
            if para[i] or laugh(ln):
                continue
            for j, o in enumerate(lines):
                hl, ho = min(ln["w"], ln["h"]), min(o["w"], o["h"])  # same lettering size only
                dy = abs((ln["y"] + ln["h"] / 2) - (o["y"] + o["h"] / 2))
                # a paragraph's lines stack: one beside it on the same row is something else
                if para[j] and max(hl, ho) < 1.4 * min(hl, ho) \
                        and 0.5 * min(hl, ho) < dy < 1.6 * max(hl, ho) \
                        and min(ln["x"] + ln["w"], o["x"] + o["w"]) - max(ln["x"], o["x"]) > -0.5 * ln["h"]:
                    para[i] = True
                    break
      return para
    # (a two-word line of rare words and no punctuation, "ONGAH GA", is an effect read in two
    # parts, not a sentence to stack dialogue on)
    en_repeats = [(x, y, h, sound) for x, y, h, t in en_lines or [] if (sound := _repeated_sfx(t))]
    # A big effect of one sound beaten out ("TUM TUM!! TUM DUTUUUM!!", read as one line with
    # "TU" and "DU", which are Portuguese words): a rare word of 3+ letters said twice or more,
    # drawn at twice the dialogue size, is no sentence; nor is another read of it at that size
    # ("TUM TU") whose rare words are that sound
    big_multi = lambda ln: ln["multi"] and min(ln["w"], ln["h"]) > 2 * tall and not ln["stop"]
    rare = lambda ln: [t for t in ln["tok"].upper().split() if len(t) >= 3 and t not in _COMMON]
    for ln in lines:
        toks = ln["tok"].upper().split()
        ln["chant"] = big_multi(ln) and any(toks.count(t) >= 2 for t in rare(ln))
    chant_words = {t for ln in lines if ln["chant"] for t in rare(ln)}
    for ln in lines:
        if big_multi(ln) and rare(ln) and set(rare(ln)) <= chant_words:
            ln["chant"] = True
    for ln in lines:
        cx, cy = ln["rect"][0]
        size = min(ln["w"], ln["h"])
        # A source effect can repeat the same sound in smaller print than the large-effect
        # cutoff, and Lens can read it both joined and spaced ("TAPTAP TA" / "TAP TAP TAP TAP").
        ln["repeats"] = {
            sound for x, y, height, sound in en_repeats
            if 1.3 * height < size and np.hypot(cx - x, cy - y) < 2 * size
        } if size > tall and _repeated_sfx(ln["text"]) else set()
        # (or a comma inside it: "CHEGA, LOKI!!")
        ln["prose"] = ln["multi"] and not ln["repeats"] and not ln["chant"] and (
            ln["stop"] or re.search(r",\s", ln["text"]) or len(ln["tok"].split()) >= 3
            or any(t.upper() in _COMMON for t in ln["tok"].split()))
    # (a lone letter, "A", is as often a misread glyph of the art as a word: it seeds nothing)
    # (nor does a word drawn at twice the dialogue size: "UM!!" read out of a huge "DUUUM!!")
    para = grow([ln["prose"] or (len(ln["tok"]) >= 2 and ln["tok"].upper() in _COMMON
                                 and min(ln["w"], ln["h"]) < 2 * tall) for ln in lines])
    # a column of lone words at dialogue or shouting size, stacked line under line and centred on each
    # other, is a bubble's sentence one word a line ("QUERIA / MORRER / !!!", OP 1197): an
    # effect is drawn bigger, or runs on in a row; one effect stacked twice is the same word. A cry
    # lettered the same way ("UKIKI / KIII!!", "KYAHO / OU!!") repeats a syllable, holds a letter
    # or is spelt as no Portuguese word is (KY, GY, W, a final H)
    cry_spelling = re.compile(r"(.)\1\1|(..+)\2|[KG]Y|W|[AEIOU]H$")

    def colw(ln):
        sz = min(ln["w"], ln["h"])
        t = ln["tok"].upper()
        return not ln["multi"] and len(t) >= 2 and sz < 1.5 * tall and abs((ln["rect"][2] + 45) % 90 - 45) < 8 \
            and not cry_spelling.search(t) \
            and re.search(r"[AEIOUÁÉÍÓÚÂÊÔÃÕ]", t)
    for i, ln in enumerate(lines):
        if para[i] or not colw(ln):
            continue
        for j, o in enumerate(lines):
            # (nor a laugh down the art, "WA / HA / HA / HA" on OP 1198 p4: a word repeated down
            # its own column is a cry, not a sentence)
            if j == i or not colw(o) or _same_word(ln["tok"], o["tok"]) or laugh(ln) or laugh(o):
                continue
            hl, ho = min(ln["w"], ln["h"]), min(o["w"], o["h"])
            dy = abs((ln["y"] + ln["h"] / 2) - (o["y"] + o["h"] / 2))
            if max(hl, ho) < 1.25 * min(hl, ho) and 0.8 * max(hl, ho) < dy < 1.8 * max(hl, ho) \
                    and abs((ln["x"] + ln["w"] / 2) - (o["x"] + o["w"] / 2)) < 0.25 * max(ln["w"], o["w"]):
                para[i] = True
                break
    # another Lens read of a paragraph's line at the same spot is that line, whatever size this
    # read gave its box ("KAMABAKKA" read taller than "KAMABAKKA...)" under "REINO DE", OP 1197)
    # (nor a read of part of it, boxed inside the full line: "Stadella" of "Tradução: Isabela
    # Stadella", "Locali" of "Localizado por: Comikey Media Inc."; on flat print a lone read is
    # otherwise taken for an effect and kept as printed, cutting a hole in the line's erase)
    # Limit partial reads to prose lines. A quoted display word can also seed a paragraph
    # ("JAM" read out of 'JAMBE"!!!' in a two-line attack name).
    lt_ = lambda t: re.sub(r"[^A-Z]", "", t.upper())
    on = lambda r, c: cv2.pointPolygonTest(cv2.boxPoints(r).astype(np.float32), c, False) >= 0
    def part_of(ln, o):
        a, b = lt_(ln["tok"]), lt_(o["tok"])
        if len(a) < 3 or a not in b:
            return False
        box = cv2.boxPoints(ln["rect"]).astype(np.float32)
        area, _ = cv2.intersectConvexConvex(box, cv2.boxPoints(o["rect"]).astype(np.float32))
        return area >= 0.8 * cv2.contourArea(box)
    for i, ln in enumerate(lines):
        if not para[i] and not ln["multi"] and len(lt_(ln["tok"])) >= 3 and any(
                para[j] and j != i
                and (lt_(o["tok"]) == lt_(ln["tok"]) or (o["prose"] and part_of(ln, o)))
                and (on(o["rect"], ln["rect"][0]) or on(ln["rect"], o["rect"][0])) for j, o in enumerate(lines)):
            para[i] = True
    # floating dialogue on art ("EM / KANAGAWA, / HÁ VÁRIAS"): a common word stacked with a
    # sentence's lines, whose own seeds are multi-word or punctuated lines, not common words
    sent = grow([ln["prose"] or ln["stop"] for ln in lines])
    flags, flats, big_, inbub, balloons, paper_labels = [], [], [], [], {}, []
    plate_area, plate_label = [], []  # the paper region round each line: a sign plate or a balloon's paper
    surround = []  # the line sits inside a closed paper area with a margin all round: a balloon's paper
    # closed white areas (bubbles): a paper region that does not reach the page edge
    pn, plab, pst, _ = cv2.connectedComponentsWithStats((th_gray > 200).astype(np.uint8), connectivity=4)
    trails = lambda ln: re.search(r"\.\.|…", ln["text"])
    def stacked_on(ln):
        hl = min(ln["w"], ln["h"])
        cy = ln["y"] + ln["h"] / 2
        return any(o is not ln and not _same_word(o["tok"], ln["tok"]) and 0.6 * hl < min(o["w"], o["h"]) < 1.6 * hl
                   and 0.5 * hl < abs(o["y"] + o["h"] / 2 - cy) < 1.8 * hl
                   and min(ln["x"] + ln["w"], o["x"] + o["w"]) - max(ln["x"], o["x"]) > 0 for o in lines)
    for ln, p in zip(lines, para):
        corners = cv2.boxPoints(ln["rect"]).astype(np.int32)
        g = max(4, int(0.6 * min(ln["w"], ln["h"])))
        rx, ry, rw, rh = cv2.boundingRect(corners)
        near = np.s_[max(0, ry - g - 1):max(0, ry + rh + g + 1), max(0, rx - g - 1):max(0, rx + rw + g + 1)]
        box = np.zeros(plab[near].shape, np.uint8)
        if box.size:
            cv2.fillPoly(box, [corners - (near[1].start, near[0].start)], 1)
            ring = cv2.dilate(box, np.ones((2 * g + 1, 2 * g + 1), np.uint8)) & (1 - box)
        else:
            ring = box
        n = max(1, int(ring.sum()))
        paper_pixels = np.count_nonzero(ring & paper[near])
        ink_pixels = np.count_nonzero(ring & ink[near])
        flat = (paper_pixels + ink_pixels) / n
        flats.append(flat)
        ls, cnt = np.unique(plab[near][(ring > 0) & (th_gray[near] > 200)], return_counts=True)
        ls, cnt = ls[ls > 0], cnt[ls > 0]
        paper_labels.append(ls[cnt.argmax()] if len(ls) and paper_pixels > 0.5 * n else 0)
        plate_area.append(int(pst[ls[cnt.argmax()]][4]) if len(ls) else 0)
        plate_label.append(int(ls[cnt.argmax()]) if len(ls) else 0)
        if len(ls):
            label = ls[cnt.argmax()]
            x_, y_, w_, h_, a_ = pst[label]
            closed = not (x_ == 0 or y_ == 0 or x_ + w_ == W or y_ + h_ == H)
            inbub.append(closed and a_ < 15 * ln["w"] * ln["h"])
            # (a balloon's paper leaves a white margin round its lettering and fills its outline;
            # a hat brim's white strip runs to the line's edge and winds along the art, "CHAK" on
            # the brim by the cleaver)
            m_ = 0.25 * min(ln["w"], ln["h"])
            fill = a_ / max(1.0, w_ * h_)
            surround.append(closed and fill >= 0.4 and ln["x"] - x_ >= m_ and (x_ + w_) - (ln["x"] + ln["w"]) >= m_
                            and ln["y"] - y_ >= m_ and (y_ + h_) - (ln["y"] + ln["h"]) >= m_)
            if inbub[-1] and len(ln["tok"]) >= 2:
                balloons.setdefault(label, []).append(len(flags))
        else:
            inbub.append(False)
            surround.append(False)
        # a common word ("AH") is an effect only when drawn on art, never in a bubble or caption
        # ("MAS..." trailing off is dialogue: an ellipsis ends a common word's sentence)
        com = ln["tok"].upper() in _COMMON
        if com and re.search(r"\.\s*$", ln["text"]):
            flags.append((False, g))
            big_.append(False)
            continue
        # an effect Lens read as two words ("ZASH LASK"): no common word and drawn far larger
        # than the dialogue, as no bubble's line is
        # or spaced out letter by letter ("A A A A A H!!", read "A HI" and lone "A"s)
        sz = min(ln["w"], ln["h"])
        # A smaller slanted label can have light strokes on solid ink (BRUUM on OP 1198 p2).
        tilted_on_ink = (0.5 * tall < sz <= 0.75 * tall and len(ln["tok"]) >= 3 and ln["tok"].isupper()
                         and abs((ln["rect"][2] + 45) % 90 - 45) >= 12
                         and ink_pixels > max(0.4 * n, 2 * paper_pixels)
                         and np.mean(plab[near][box > 0] != 0) > 0.1)
        big = bool(ln["tok"]) and (ln["chant"] or (sz > 1.5 * tall and ln["multi"] and not any(t.upper() in _COMMON for t in ln["tok"].split()))
                                   or (sz > tall and ln["multi"] and all(len(t) <= 2 for t in ln["tok"].split()))
                                   # (a lone word at twice the dialogue size on the art, even a
                                   # common one: "UM!!", the part Lens read of "DUUUM!!")
                                   or (sz > 2 * tall and not ln["multi"] and len(ln["tok"]) >= 2 and not inbub[-1] and not p))
        flags.append(((ln["repeats"] or big or (not (p and not com) and not (com and sent[len(flags)]) and not ln["multi"]
                               and (flat < 0.4 or (not com and min(ln["w"], ln["h"]) > tall)
                                    # (or on flat print out of any bubble or sentence, lettered well above
                                    # the dialogue size: "BRUM" on OP 1198 p2, whose big dialogue
                                    # lifts the size bar)
                                    # (alone, not trailing off: a cry stacked in lines or ending in
                                    # "...", "Arf..." or "GA HA / HA HA", is a bubble's speech)
                                    or (not com and not sent[len(flags)] and not inbub[-1]
                                        and (sz > 0.75 * tall or tilted_on_ink) and not trails(ln)
                                        and not stacked_on(ln)))))
                      and not ln["stop"] and (len(ln["tok"]) >= 2 or big), g))
        big_.append(big)
        if os.environ.get("MT_DBG"):
            print("line", "BUB" if inbub[-1] else "", repr(ln["text"]), int(ln["x"]), int(ln["y"]), int(ln["h"]), "para", p, "sent", sent[len(flags) - 1],
                  "flat %.2f" % flat, "tall %.0f" % tall, "sfx", flags[-1][0])
    # a shout in a bubble one word a line, at shouting size on plain paper ("ESCUDO" / "DELE!!!",
    # OP 1197 p14): a lone word of a sentence stacked under or over another of its sentence's
    # words at the same size is dialogue, not an effect
    for i, ln in enumerate(lines):
        if not flags[i][0] or ln["multi"] or big_[i] or ln["repeats"] or not sent[i] or flats[i] < 0.6:
            continue
        hl = min(ln["w"], ln["h"])
        for j, o in enumerate(lines):
            if j == i or flags[j][0] or not sent[j] or _same_word(o["tok"], ln["tok"]):
                continue
            ho = min(o["w"], o["h"])
            dy = abs((ln["y"] + ln["h"] / 2) - (o["y"] + o["h"] / 2))
            # (centred on each other, in the same bubble or none: an effect beside a bubble's
            # "Arf" is not its line, "CREEC..." on OP 1197 p12)
            if max(hl, ho) < 1.3 * min(hl, ho) and 0.5 * max(hl, ho) < dy < 1.6 * max(hl, ho) \
                    and inbub[i] == inbub[j] \
                    and abs((ln["x"] + ln["w"] / 2) - (o["x"] + o["w"] / 2)) < 0.25 * max(ln["w"], o["w"]):
                flags[i] = (False, flags[i][1])
                if os.environ.get("MT_DBG"):
                    print("shout column:", repr(ln["text"]), "under", repr(o["text"]), flush=True)
                break
    # Lens often reads one effect twice, once at another angle ("GHOO" turned, "GHOOO" level;
    # "OOHM" and "WHOO" upside down): a lone word whose centre lies in a kept effect's box is
    # that effect, else its dialogue box would cut the kept one open
    # The other way round too: a lone line whose box holds a kept effect's centre is a read of
    # several effects run together ("GYAAHAAH" over "GYAAH—" and "AAH—")
    def dups():
        inside = lambda r, c: cv2.pointPolygonTest(cv2.boxPoints(r).astype(np.float32), c, False) >= 0
        for i, (ln, p) in enumerate(zip(lines, para)):
            # (a common word, "UM!!" read out of "BRUUM!!", unless it is in a sentence)
            # (a read of a kept effect with its trailing dots seen as a period, "ZSH." of "ZSH...",
            # is that effect too, sentence or not; never a paragraph's line, "KAMABAKKA...)")
            lt_ = lambda t: re.sub(r"[^A-Z]", "", t.upper())
            same_kept = lambda o: lt_(o["tok"]) == lt_(ln["tok"])
            if flags[i][0] or len(ln["tok"]) < 2 or ln["multi"]:
                continue
            loose = (p and (ln["tok"].upper() not in _COMMON or sent[i])) or ln["stop"]
            for o, (sf, g) in zip(lines, flags):
                if sf and o is not ln and (not loose or (same_kept(o) and not p)) \
                        and (inside(o["rect"], ln["rect"][0]) or inside(ln["rect"], o["rect"][0])):
                    flags[i] = (True, flags[i][1])
                    break
    dups()
    # spaced letters ("A  A  A  A  H!!"): a lone big letter on the row of a spaced line or of
    # another such letter (a lone big glyph elsewhere is a misread of the art)
    one = [len(ln["tok"]) == 1 and min(ln["w"], ln["h"]) > tall for ln in lines]
    for i, ln in enumerate(lines):
        if not one[i] or flags[i][0]:
            continue
        hl = min(ln["w"], ln["h"])
        for j, o in enumerate(lines):
            if j != i and (one[j] or big_[j]) and abs((o["y"] + o["h"] / 2) - (ln["y"] + ln["h"] / 2)) < 0.5 * hl \
                    and 0.7 < min(o["w"], o["h"]) / hl < 1.4 \
                    and min(abs(o["x"] - ln["x"] - ln["w"]), abs(ln["x"] - o["x"] - o["w"])) < 2.5 * hl:
                flags[i] = (True, flags[i][1])
                break
    # the English page letters the same sound as a lone label ("BAAM!!" / "BAM!!"): both
    # editions call it an effect, whatever its size or what is round it
    lone_en = _en_lone(en_words)
    for i, (ln, p) in enumerate(zip(lines, para)):
        if flags[i][0] or p or ln["multi"] or ln["stop"] or ln["tok"].upper() in _COMMON:
            continue
        for w in lone_en:
            # not in a closed bubble: there a name both editions letter ("NEFELTARI", "TOUGO" /
            # "TOGO") is dialogue
            if _same_word(ln["tok"], w["text"]) and not inbub[i]:
                flags[i] = (True, flags[i][1])
                break
    # both editions label the same Japanese effect: a lone source word right where the English
    # page has a lone label word ("DON" / "DOOM", "DONGAHGA" / "CLAK-CLAK") is the source's label
    for i, (ln, p) in enumerate(zip(lines, para)):
        if flags[i][0] or p or ln["prose"] or ln["stop"] or inbub[i] or len(ln["tok"]) < 2 \
                or ln["tok"].upper() in _COMMON:
            continue
        hl = min(ln["w"], ln["h"])
        c = ln["rect"][0]
        if any(np.hypot(cx - c[0], cy - c[1]) < 2.5 * max(hl, eh) for cx, cy, eh, _ in en_pos or []):
            flags[i] = (True, flags[i][1])
    # A standalone common Portuguese word can be misread as an effect when its
    # white balloon reaches the page edge. If the English page has lettering at
    # that same location, treat it as dialogue. This covers short translations
    # such as ``MAS...`` / ``BUT...`` and ``NÃO`` / ``TELL ME`` without waiving
    # uncommon or repeated sound effects.
    for i, ln in enumerate(lines):
        if not flags[i][0] or ln["multi"] or ln["stop"] or inbub[i]:
            continue
        token = ln["tok"].upper()
        if token not in _COMMON or len(re.sub(r"[^A-ZÁÉÍÓÚÂÊÔÃÕ]", "", token)) < 3:
            continue
        cx, cy = ln["rect"][0]
        hl = min(ln["w"], ln["h"])
        for ex, ey, eh, et in en_lines or ():
            if np.hypot(ex-cx, ey-cy) > 5.0 * max(hl, eh):
                continue
            if len(et.split()) >= 2 or re.search(r"[.!?…]", et) or len(et) >= 3:
                flags[i] = (False, flags[i][1])
                break
    # The same positional test handles short Portuguese phrases that Lens
    # joins with a hyphen or truncates, such as ``MEXA-SE!!`` and ``DE PE...``.
    # Preserve a proper name when the English lettering is identical.
    for i, ln in enumerate(lines):
        if not flags[i][0] or inbub[i]:
            continue
        source_token = norm_text(ln["text"])
        if not source_token or ("-" not in ln["text"] and not ln["multi"]):
            continue
        cx, cy = ln["rect"][0]
        hl = min(ln["w"], ln["h"])
        for ex, ey, eh, et in en_lines or ():
            if np.hypot(ex-cx, ey-cy) > 4.5 * min(hl, eh):
                continue
            target_token = norm_text(et)
            if target_token and (target_token == source_token or _same_word(target_token, source_token)):
                continue
            if _likely_english_dialogue(et):
                flags[i] = (False, flags[i][1])
                break
    # a cry cut off by a dash on the art, out of any bubble or sentence and spelt as a cry ("VAH-" and
    # "GYAAH-" of a crowd, OP 1199 p1, whose English labels Lens did not read): an effect, though
    # the dash reads as punctuation
    for i, (ln, p) in enumerate(zip(lines, para)):
        lt_c = re.sub(r"[^A-Z]", "", ln["tok"].upper())
        if flags[i][0] or p or inbub[i] or sent[i] or ln["multi"] or len(lt_c) < 3 \
                or not re.search(r"[-–—]\s*$", ln["text"]) or not cry_spelling.search(lt_c):
            continue
        flags[i] = (True, flags[i][1])
        if os.environ.get("MT_DBG"):
            print("cut cry:", repr(ln["text"]), flush=True)
    # a common word drawn well above the dialogue size on the art, where the English page letters
    # a label of that sound ("DO" / "DOOM!!" by ド, OP 1197 p13): the effect, not the word "do"
    lt3 = lambda t: re.sub(r"[^A-Z]", "", t.upper())
    for i, ln in enumerate(lines):
        hl = min(ln["w"], ln["h"])
        if flags[i][0] or ln["multi"] or ln["stop"] or inbub[i] or len(lt3(ln["tok"])) < 2 or hl < 1.5 * tall:
            continue
        c = ln["rect"][0]
        if any(lt3(t_).startswith(lt3(ln["tok"])) and np.hypot(cx - c[0], cy - c[1]) < 2.5 * max(hl, eh)
               for cx, cy, eh, t_ in en_pos or []):
            flags[i] = (True, flags[i][1])
    # the same words in both editions, the source's in display lettering (an attack's name,
    # "COLLIER"!!, drawn bigger than its dialogue): the source's own lettering stays (owner,
    # 2026-11-25: it looks better). Dialogue-size lines go English, one font for the dialogue
    # (every source word in the English line: "IFRIT" of "IFRIT JAMBE", not "HARALD TAMBÉM" of
    # "HARALD"; and no sentence punctuation, "MIMOSA." is a name said)
    wds = lambda t: [w for w in re.split(r"[^A-Z]+", t.upper()) if w]
    matched = []  # lines kept as the source's own lettering, with a dialogue line's margin
    for i, ln in enumerate(lines):
        hl = min(ln["w"], ln["h"])
        t = wds(ln["text"])
        # (a credit or title on the art, "DE TAKERU HOKAZONO" / "By Takeru Hokazono": its names
        # match whatever the small words; never in a bubble)
        credit = False  # (a credit rule kept "DE EIICHIRO ODA" and cut the lines round it)
        # (a listed ability name alone on its line: at any size and punctuation, "MIMOSA.")
        named = _only_name(ln["text"])
        if flags[i][0] or (hl <= tall and not named) or sum(map(len, t)) < 3 \
                or (re.search(r"[.,?;:]\s*$", ln["text"]) and not named):
            continue
        c = ln["rect"][0]
        for cx, cy, eh, et in en_lines or []:
            e = wds(et)
            hit = [any(a == b or _same_word(a, b) for b in e) for a in t]
            if e and (all(hit) or (credit and sum(hit) >= 2 and all(h_ or len(a) <= 2 for h_, a in zip(hit, t)))) \
                    and np.hypot(cx - c[0], cy - c[1]) < 3 * max(hl, eh):
                # (a dialogue line's tight margin: it is lettering in a bubble, with no Japanese
                # effect round it to clear, and a wide one reaches the next panel's letters)
                flags[i] = (True, max(2, flags[i][1] // 4))
                matched.append(i)
                break
    # A small sign printed on the art (a staff badge, a shop plate) carries the same words in
    # both editions ("NAGUMO YOICHI" / "YOICHI NAGUMO"): the source's own print stays whole, a
    # name needs no translation and the English page's tiny print upscales to a smear. Only a
    # plate tight round its lettering qualifies: a balloon holds far more paper than its words.
    for i, ln in enumerate(lines):
        hl = min(ln["w"], ln["h"])
        t = wds(ln["text"])
        lbl = plate_label[i]
        if flags[i][0] or not lbl or hl >= 0.5 * tall or len(t) < 2 or sum(map(len, t)) < 4 \
                or ln["prose"] or re.search(r"[.,?;:]\s*$", ln["text"]):
            continue
        # (a plate: the paper region round the line is a few times the line's own box)
        if plate_area[i] > 6 * ln["w"] * ln["h"]:
            continue
        c = ln["rect"][0]
        # (the words in any order: the name line reads "NAGUMO YOICHI" here, "YOICHI NAGUMO" there)
        if any(sorted(t) == sorted(wds(et)) and len(wds(et)) >= 2 and eh < 0.7 * tall
               and np.hypot(cx - c[0], cy - c[1]) < 3 * max(hl, eh) for cx, cy, eh, et in en_lines or []):
            # the plate's paper and its lettering, from the source print (the paper region's
            # outer contour is filled: the glyphs are holes in it)
            x_, y_, w_, h_, _ = pst[lbl]
            face = (plab[y_:y_ + h_, x_:x_ + w_] == lbl).astype(np.uint8)
            contours, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(face, contours, -1, 1, cv2.FILLED)
            source_balloon[y_:y_ + h_, x_:x_ + w_] |= face
    dups()
    # The same small label can sit on both dark art and lighter paper (the two "DON"s
    # on OP 1199 p3). Match its size and spelling outside any bubble or sentence.
    repeated_on_art = [ln for i, ln in enumerate(lines) if flags[i][0] and not inbub[i]
                       and flats[i] < 0.4 and not ln["multi"] and not ln["stop"]]
    for i, ln in enumerate(lines):
        if flags[i][0] or inbub[i] or para[i] or sent[i] or ln["multi"] or ln["stop"] \
                or ln["tok"].upper() in _COMMON or len(ln["tok"]) < 3 or flats[i] >= 0.65:
            continue
        if any(ln["tok"].upper() == o["tok"].upper() and 0.8 < ln["h"] / o["h"] < 1.25
               and 0.8 < ln["w"] / o["w"] < 1.25
               and np.hypot(*(np.subtract(ln["rect"][0], o["rect"][0]))) > 2 * ln["h"]
               for o in repeated_on_art):
            flags[i] = (True, flags[i][1])
    # an effect lettered over two lines ("AAH-" / "GYAH-"): a lone word stacked right under or
    # over a kept one, same size and angle, is its second line, wherever it sits
    for _ in range(2):
        for i, (ln, p) in enumerate(zip(lines, para)):
            if flags[i][0] or p or ln["stop"] or len(ln["tok"]) < 2 or ln["tok"].upper() in _COMMON:
                continue
            hl = min(ln["w"], ln["h"])
            for o, (sf, g) in zip(lines, flags):
                ho = min(o["w"], o["h"])
                if sf and o is not ln and max(hl, ho) < 1.3 * min(hl, ho) \
                        and abs((ln["rect"][2] - o["rect"][2] + 45) % 90 - 45) < 12 \
                        and np.hypot(ln["rect"][0][0] - o["rect"][0][0], ln["rect"][0][1] - o["rect"][0][1]) < 1.6 * max(hl, ho):
                    flags[i] = (True, flags[i][1])
                    break
    # A source label and the English label beside the same drawn Japanese effect: both editions
    # letter that effect's kana, which neither page's OCR reads, and each prints its own small
    # label beside it ("BRUK BRUK" under ギギ/ポポ with "RIIIIP." / "THROB"; "CHAK" on the hat brim
    # by チャッ with "SHING"). The source's own label stays whole and the English label is not
    # pasted. Only a label of its own (_pt_label), outside a closed balloon, whose nearest kana
    # cluster is the nearest to an English label too, qualifies; every other line keeps today's rule.
    if en_src is not None and en_boxes:
        # (only pages with a source label of their own pay for the kana search)
        cand = [i for i, (ln, p) in enumerate(zip(lines, para))
                if not flags[i][0] and not p and not ln["prose"] and not ln["stop"]
                and not surround[i] and _pt_label(ln["text"])]
        groups = en_label_groups(en_boxes) if cand else []
        if groups:
            kana = kana_clusters(th_gray, en_src, src_words, en_boxes)
            if kana:
                ptb = [cv2.boxPoints(ln["rect"]) for ln in lines]
                ptb = [(float(np.min(p[:, 0])), float(np.min(p[:, 1])),
                        float(np.max(p[:, 0])), float(np.max(p[:, 1]))) for p in ptb]
                gdist = lambda b, c: np.hypot(max(0.0, c[0] - b[2], b[0] - c[2]),
                                              max(0.0, c[1] - b[3], b[1] - c[3]))
                gsize = lambda b: min(b[2] - b[0], b[3] - b[1])
                for i, (ln, p) in enumerate(zip(lines, para)):
                    if flags[i][0] or p or ln["prose"] or ln["stop"] or surround[i] \
                            or not _pt_label(ln["text"]):
                        continue
                    hpt = min(ln["w"], ln["h"])
                    k_pt = min(range(len(kana)), key=lambda j: gdist(ptb[i], kana[j]))
                    if gdist(ptb[i], kana[k_pt]) > 2.5 * hpt:
                        continue
                    for grp in groups:
                        if gdist(grp, kana[k_pt]) > 2.5 * max(gsize(grp), 1.0):
                            continue
                        if min(range(len(kana)), key=lambda j: gdist(grp, kana[j])) != k_pt:
                            continue
                        if gdist(ptb[i], grp) > max(hpt, gsize(grp)):
                            continue
                        flags[i] = (True, flags[i][1])
                        paired.append(grp)
                        if os.environ.get("MT_DBG"):
                            print("paired label:", repr(ln["text"]), "with", grp, flush=True)
                        break
    inside_ = lambda r, c: cv2.pointPolygonTest(cv2.boxPoints(r), c, False) >= 0
    dialogue = []
    for i, ln in enumerate(lines):
        tokens = ln["tok"].upper().split()
        common = any(t in _COMMON or re.sub(r"(.)\1{2,}$", r"\1", t) in _COMMON for t in tokens)
        ordinary = ln["multi"] and not any(cry_spelling.search(t) for t in tokens)
        prose = para[i] or ln["prose"] or (ln["stop"] and i not in matched)
        # Lens can lose the notes in a large effect that repeats a sound with a longer
        # ending ("DON♪ DON♪ DONGAH"). The three-word prose heuristic alone then fires.
        rhythm = big_[i] and len(tokens) >= 3 and len(tokens[0]) >= 3 and tokens[0] == tokens[1] \
            and all(t.startswith(tokens[0]) for t in tokens) and any(t != tokens[0] for t in tokens) \
            and not ln["stop"] and "," not in ln["text"]
        dialogue.append((common or ((ordinary or prose) and not (rhythm or ln["repeats"]))) and not _only_name(ln["text"]))
    translated = _translated_speech(lines, flags, paper_labels, en_lines, plab, pst)
    translated |= _overlapping_speech(lines, flags, en_boxes, para, matched, surround)
    translated |= _prose_fragments(lines, flags, para)
    # Short connectives often end a translated caption several lines
    # below the shorter English text. Use the source paragraph itself.
    translated.update(i for i, ln in enumerate(lines)
                      if para[i] and ln["tok"].upper() in _COMMON
                      and len(ln["tok"]) >= 3 and min(ln["w"], ln["h"]) <= tall)

    # A stylized Portuguese shout can look like a standalone SFX to the source
    # classifier. When the aligned English edition puts ordinary sentence text
    # at the same location, classify the source line as dialogue before the
    # retained-effect masks are built. This catches reflowed lines such as
    # ``PENSE...!!``/``THINK!`` and ``MEXA-SE!!``/``MOVE!!`` while leaving
    # genuine labels such as CLANG/FWOOH untouched.
    for i, ln in enumerate(lines):
        if not flags[i][0] or i in translated or not en_lines:
            continue
        cx, cy = ln["rect"][0]
        source_token = norm_text(ln["text"])
        height = min(ln["w"], ln["h"])
        # A large effect can lie within several line heights of an unrelated
        # speech bubble. Require actual overlap unless the source itself has
        # dialogue punctuation, a common connective or multiple words.
        prose_hint = (ln["tok"].upper() in _COMMON or ln["multi"] or
                      bool(re.search(r"[!?…-]|\.{2,}", ln["text"])))
        candidates = []
        for ex, ey, ew, eh, et in en_boxes or ():
            if not prose_hint and (abs(ex-cx) >= .42*(ln["w"] + ew)
                                   or abs(ey-cy) >= .42*(ln["h"] + eh)):
                continue
            if np.hypot(ex - cx, ey - cy) > 4.5 * min(height, eh):
                continue
            target = norm_text(et)
            if not target or target == source_token or _same_word(target, source_token):
                continue
            if _likely_english_dialogue(et):
                candidates.append((np.hypot(ex - cx, ey - cy), eh, et))
        if candidates:
            translated.add(i)
            if os.environ.get("MT_DBG"):
                print("aligned dialogue:", repr(ln["text"]), "->", repr(min(candidates)[2]), flush=True)
    translated.update(i for i, ln in enumerate(lines) if flags[i][0]
                      and _ordinary_print(ln, H, en_boxes))
    # An apology or other one-word reply can occupy two lines in the
    # translation. Include the short line directly above the phrase, even
    # if OCR read its final capital I as a lower-case l.
    for ex, ey, ew, eh, reply in en_boxes or ():
        if norm_text(reply) not in {"sorry", "thanks", "please"}:
            continue
        for i, ln in enumerate(lines):
            cx, cy = ln["rect"][0]
            if (abs(cx-ex) < .55*(ew+ln["w"]) and abs(cy-ey) < 1.4*eh
                    and .55*eh < ln["h"] < 1.6*eh and len(ln["tok"]) >= 2):
                translated.add(i)
    for i in translated:
        flags[i] = (False, flags[i][1])
        dialogue[i] = True
        # OCR boxes are tight around brush lettering. Grow only across dark
        # source strokes so a broad paragraph box does not erase panel art.
        ln = lines[i]
        m = max(2, flags[i][1])
        band = np.zeros_like(text)
        cv2.fillPoly(band, [cv2.boxPoints((ln["rect"][0],
                                           (ln["rect"][1][0] + 2 * m,
                                            ln["rect"][1][1] + 2 * m),
                                           ln["rect"][2])).astype(np.int32)], 1)
        text[band > 0] |= th_gray[band > 0] < 245
        if os.environ.get("MT_DBG"):
            print("translated speech:", repr(lines[i]["text"]), flush=True)
    for label, candidates in balloons.items():
        # Give overlapping reads of a prose line the same decision. An oversized
        # duplicate outside the balloon can otherwise cut through the nearby English art.
        prose_reads = [i for i in candidates if lines[i]["prose"] and not flags[i][0]]
        for i in candidates:
            ln = lines[i]
            if flags[i][0] and ln["prose"] and any(
                    ln["tok"] == lines[j]["tok"] and inside_(ln["rect"], lines[j]["rect"][0])
                    for j in prose_reads):
                flags[i] = (False, flags[i][1])
        if not any(flags[i][0] for i in candidates):
            continue
        x, y, w, h, _ = pst[label]
        white = (plab[y:y + h, x:x + w] == label).astype(np.uint8)
        region = white.copy()
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(region, contours, -1, 1, cv2.FILLED)
        group = []
        on_art = set()
        for i in candidates:
            rect = lines[i]["rect"]
            cx, cy = map(int, rect[0])
            if not (x <= cx < x + w and y <= cy < y + h and region[cy - y, cx - x]):
                continue
            if flags[i][0] and (flats[i] < 0.4 or not dialogue[i]):
                points = cv2.boxPoints(rect).astype(np.int32)
                box = np.zeros_like(region)
                cv2.fillPoly(box, [points - np.array([x, y], np.int32)], 1)
                area = cv2.contourArea(points)
                if flats[i] < 0.4 and np.count_nonzero(box & white) < 0.4 * area:
                    on_art.add(i)
                # A sound effect crossing the rim can pick up the same paper in its OCR ring.
                if not dialogue[i] and np.count_nonzero(box & region) < 0.9 * area:
                    continue
            group.append(i)
        if not any(flags[i][0] for i in group):
            continue
        # A shorter or partial reading of a repeated cry ("KIH! KIH!" / "KIH") inherits
        # the kept cry's decision. Display-matched words still need to match as a whole.
        cries = {word for i in group if flags[i][0] and not dialogue[i] and i not in matched
                 for word in lines[i]["tok"].upper().split()}
        display = [lines[i]["rect"] for i in group if i in matched and not dialogue[i]]
        for i in group:
            ln = lines[i]
            tok = ln["tok"].upper()
            if not dialogue[i] and (tok in cries or any(inside_(r, ln["rect"][0]) for r in display)):
                flags[i] = (True, flags[i][1])
        # Lens can split a listed name over stacked rows ('"IFRIT' / 'JAMBE"!!!').
        # Check the complete display match in reading order, counting duplicate reads once.
        name_rows = [i for i in group if i in matched]
        split_name = set()
        if KEEP_NAMES and len(name_rows) > 1 and any(dialogue[i] for i in name_rows) \
                and all("?" not in lines[i]["text"] for i in name_rows):
            distinct = []
            for i in sorted(name_rows, key=lambda i: lines[i]["rect"][0][1]):
                ln = lines[i]
                if not any(ln["tok"].upper() == lines[j]["tok"].upper()
                           and (inside_(lines[j]["rect"], ln["rect"][0])
                                or inside_(ln["rect"], lines[j]["rect"][0]))
                           for j in distinct):
                    distinct.append(i)
            if len(distinct) > 1 and _only_name(" ".join(lines[i]["text"] for i in distinct)):
                split_name.update(name_rows)
        if all(flags[i][0] and (not dialogue[i] or i in split_name) for i in group):
            # The contour can wrap around text outside the candidate group. Check
            # every enclosed OCR center before copying the whole area from source.
            enclosed = []
            for i, ln in enumerate(lines):
                cx, cy = map(int, ln["rect"][0])
                if x <= cx < x + w and y <= cy < y + h and region[cy - y, cx - x]:
                    enclosed.append(i)
            if all((not dialogue[i] or i in split_name) and (flags[i][0] or len(lines[i]["tok"]) < 2)
                   for i in enclosed):
                source_balloon[y:y + h, x:x + w] |= region
            continue
        # Filled contours can include effects on textured art (SHAK and ZUUUM).
        group = [i for i in group if i not in on_art]
        if not any(flags[i][0] for i in group):
            continue
        # Lens can read a lyric as a display word on one row ("RORON") and dialogue on
        # the others. Resolve the mixed decision in favor of the complete English balloon.
        for i in group:
            flags[i] = (False, flags[i][1])
        # A letter can touch the rim. Close narrow gaps so that its stroke belongs to the
        # balloon's text along with the other letters.
        gap = 2 * max(2, int(0.3 * np.median([min(lines[i]["w"], lines[i]["h"]) for i in group]))) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
        speech[y:y + h, x:x + w] |= cv2.morphologyEx(region, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE)
    # Enclosed paper in the art can claim a duplicate read of a kept label (GOHM!!).
    # A near-identical box read outside the balloon identifies the same printed word.
    outside = [ln for i, ln in enumerate(lines) if flags[i][0] and not inbub[i] and not ln["multi"]]
    for i, ln in enumerate(lines):
        if flags[i][0] or not inbub[i] or dialogue[i] or sent[i] or ln["multi"] or ln["stop"]:
            continue
        if any(_same_word(ln["tok"], o["tok"]) and 0.8 < ln["h"] / o["h"] < 1.25
               and 0.8 < ln["w"] / o["w"] < 1.25
               and np.hypot(*(np.subtract(ln["rect"][0], o["rect"][0]))) < 0.25 * ln["h"]
               for o in outside):
            flags[i] = (True, flags[i][1])
    for i in _shared_chant(lines, en_boxes):
        flags[i] = (True, flags[i][1])
        big_[i] = False
    for i, label in _redrawn_effects(th_gray, en_src, lines, para, surround, en_boxes, kana_boxes):
        if i not in translated:
            flags[i] = (True, flags[i][1])
            if label is not None:
                paired.append(label)
    # a spaced line Lens read only in part ("A HI" of "A  A  A  A  A  H!"): the kept box runs on
    # along its row over ink glyphs of the same height, one letter gap at a time
    glyphs = None
    for i, ln in enumerate(lines):
        if not (flags[i][0] and big_[i]) or abs((ln["rect"][2] + 45) % 90 - 45) > 15:
            continue
        if glyphs is None:
            gn, _, gst, _ = cv2.connectedComponentsWithStats((th_gray < 100).astype(np.uint8))
            glyphs = gst[1:]
        hl = min(ln["w"], ln["h"])
        # (page-aligned bounds: the box may be turned a quarter, w and h swapped)
        bp = cv2.boxPoints(ln["rect"])
        cy = ln["rect"][0][1]
        bx0, bx1 = float(bp[:, 0].min()), float(bp[:, 0].max())
        x0, x1 = bx0, bx1
        row = [b for b in glyphs if 0.6 * hl < b[3] < 1.4 * hl and b[2] < 1.5 * hl]
        # (the row may slope: each step is level with the letter before it)
        ya = yb = cy
        ys = [cy]
        grew = True
        while grew:
            grew = False
            for b in row:
                bc = b[1] + b[3] / 2
                if x0 - 2.5 * hl < b[0] + b[2] <= x0 and abs(bc - ya) < 0.5 * hl:
                    x0, ya, grew = b[0], bc, True
                    ys.append(bc)
                if x1 <= b[0] < x1 + 2.5 * hl and abs(bc - yb) < 0.5 * hl:
                    x1, yb, grew = b[0] + b[2], bc, True
                    ys.append(bc)
        if x0 < bx0 or x1 > bx1:
            ln["rect"] = ((float(x0 + x1) / 2, float(min(ys) + max(ys)) / 2), (float(x1 - x0), float(hl + max(ys) - min(ys))), 0.0)
    # The source can stack two reads of one effect while Lens joins the English labels (FUNC / SNIFF SNIFF).
    for i, ln in enumerate(lines):
        if not en_repeats or not flags[i][0] or inbub[i] or ln["stop"] or not laugh(ln, False):
            continue
        cx, cy = ln["rect"][0]
        size = min(ln["w"], ln["h"])
        repeated_labels.update(sound for x, y, height, sound in en_repeats
                               if 0.65 * height < size < 1.5 * height and np.hypot(cx - x, cy - y) < 1.3 * height)
    # Overlapping OCR tiles can read the beginning of a caption as another,
    # shorter word. A partial read must not protect half the longer line.
    prose = [ln for ln, (effect, _) in zip(lines, flags) if ln["multi"] and not effect]
    for i, ln in enumerate(lines):
        if i in translated:
            flags[i] = (False, flags[i][1])
            continue
        if not flags[i][0] or _only_name(ln["text"]):
            continue
        token = letters[id(ln)]
        if len(token) < 4:
            continue
        for other in prose:
            if (ln["w"] < 0.72 * other["w"] and inside_(other["rect"], ln["rect"][0])
                    and 0.7 < ln["h"] / other["h"] < 1.4
                    and letters[id(other)].startswith(token)
                    and abs(ln["x"] - other["x"]) < 0.6 * ln["h"]):
                flags[i] = (False, flags[i][1])
                break
    # Independent tile crops can fuse a whole phrase into one invented
    # sound. Keep explicitly paired and repeated displays authoritative.
    for i in caption_consensus(lines, flags, para):
        if i not in matched:
            flags[i] = (False, flags[i][1])
    confirmed_displays = []
    # Repeated, oversized display lettering is sometimes split into
    # inconsistent single-word reads by adjacent tiles. Require an English
    # pair with the same repeated sound at both ends of this exact span.
    for ln in lines:
        if not _repeated_sfx(ln["text"]) or ln["h"] < .025*H or ln["w"] < 3*ln["h"]:
            continue
        x, y = ln["rect"][0]
        w, h = ln["w"], ln["h"]
        sides = [set(), set()]
        for u, v, a, b, t in en_boxes or ():
            if .15*w < abs(u-x) < .65*w and abs(v-y) < 1.2*h and _pt_label(t) and not _likely_english_dialogue(t):
                sides[int(u>x)].add(norm_text(t))
        if not sides[0].intersection(sides[1]):
            continue
        for i, other in enumerate(lines):
            u, v = other["rect"][0]
            if (abs(u-x)+other["w"]/2 < .57*w and abs(v-y) < .35*h and
                    .65*h < other["h"] < 1.4*h and not other["stop"]
                    and (not other["multi"] or _repeated_sfx(other["text"]))):
                flags[i] = (True, max(4, flags[i][1]))
                confirmed_displays.append(other)
    for ln, p, (sfx, g) in zip(lines, para, flags):
        # dialogue only claims its own box (a small margin): an effect drawn right beside a
        # paragraph keeps its full margin
        if not sfx and not p and len(ln["tok"]) < 2:
            continue  # a lone letter is a misread glyph of the art (an upside-down "M"), not dialogue
        tgt, m = (keep, g) if sfx else (text, max(2, g // 4))
        # (another read of a line kept as the source's lettering: its margin too)
        if sfx and any(inside_(ln["rect"], lines[i]["rect"][0]) or inside_(lines[i]["rect"], ln["rect"][0]) for i in matched):
            m = max(2, g // 4)
        poly = cv2.boxPoints((ln["rect"][0], (ln["rect"][1][0] + 2 * m, ln["rect"][1][1] + 2 * m),
                              ln["rect"][2])).astype(np.int32)
        cv2.fillPoly(tgt, [poly], 1)
        if want_caption and not sfx and min(ln["w"], ln["h"]) <= tall:
            cv2.fillPoly(caption, [poly], 1)
        if sfx:
            cv2.fillPoly(core, [cv2.boxPoints(ln["rect"]).astype(np.int32)], 1)
            # A horizontal extension cannot replace the original tilted box.
            original = ((ln["x"]+ln["w"]/2, ln["y"]+ln["h"]/2), (ln["w"],ln["h"]), ln["angle"])
            if original != ln["rect"]:
                for dst in (keep, core):
                    cv2.fillPoly(dst, [cv2.boxPoints(original).astype(np.int32)], 1)
            repeated_labels.update(ln["repeats"])
    for line in confirmed_displays:
        rect = ((line["x"]+line["w"]/2, line["y"]+line["h"]/2), (line["w"],line["h"]), line["angle"])
        poly = cv2.boxPoints(rect).astype(np.int32)
        for dst in (keep, core):
            cv2.fillPoly(dst, [poly], 1)
        cv2.fillPoly(text, [poly], 0)
    for line, _ in paired_sounds(src_words, en_boxes):
        w, h = line["w"], line["h"]
        rect = ((line["x"]+w/2, line["y"]+h/2), (w+6, h+6), float(np.degrees(line.get("r", 0))))
        poly = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillPoly(core, [poly], 1)
        cv2.fillPoly(keep, [poly], 1)
        cv2.fillPoly(text, [poly], 0)
    speech &= 1 - keep
    text |= speech
    return result()


_text_model_lock = threading.Lock()


@functools.lru_cache(maxsize=2)
def _text_model(name="mangajanai"):
    """Reuse local lettering models. Never fetch weights implicitly."""
    path = MODEL_DIR / MODELS[name][0]
    if not path.is_file():
        return None
    try:
        import spandrel
        import torch
    except ImportError:
        return None
    return SuperRes(path)


def upscale_lettering(tile, name):
    """A crop enlarged by a lettering model, and by how much. None without the model."""
    with _text_model_lock:
        model = _text_model(name)
        return None if model is None else (model.upscale(tile), model.scale)


def _sample_print(en, Wf, shifts, x, y, w, h, name):
    """Sample one crop directly from the original, with a single subpixel alignment."""
    sl = np.s_[y:y + h, x:x + w]
    yy, xx = np.mgrid[y:y + h, x:x + w].astype(np.float32)
    if shifts:
        xx += shifts[0][sl]
        yy += shifts[1][sl]
    u = Wf[0, 0] * xx + Wf[0, 1] * yy + Wf[0, 2]
    v = Wf[1, 0] * xx + Wf[1, 1] * yy + Wf[1, 2]
    x0, y0 = max(0, int(u.min()) - 16), max(0, int(v.min()) - 16)
    tile = en[y0:int(v.max()) + 18, x0:int(u.max()) + 18]
    if min(tile.shape[:2]) < 16:
        return None
    sample = page_workers.ask("upscale lettering", tile, name) if page_workers.asking() else upscale_lettering(tile, name)
    if sample is None:
        return None
    hi, scale = sample
    # Map pixel centres through both scales. Leave the rest of the panel alone.
    hi = cv2.GaussianBlur(hi, (0, 0), 0.35)
    return cv2.remap(hi, (u - x0 + 0.5) * scale - 0.5, (v - y0 + 0.5) * scale - 0.5,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def upscale_small_print(guide, en, Wf, shifts, region):
    """Sample a small high-resolution tile only inside confirmed lettering."""
    if not region.any() or os.environ.get("MT_SMALL_PRINT", "1") == "0":
        return
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if area < 120 or max(w, h) > 320:
            continue
        sl = np.s_[y:y + h, x:x + w]
        sample = _sample_print(en, Wf, shifts, x, y, w, h, "mangajanai")
        if sample is None:
            continue
        use = labels[sl] == i
        guide[sl][use] = clean_lettering(sample, sharpen=False)[use]


def render_letter_edges(guide, raw, paste, rects, scale, en, Wf, shifts):
    """Give black lettering a consistent edge independent of the page's art contrast.

    The sharpened guide is useful for deciding what to paste, but the curve learned
    from halftones can turn its antialiasing into lumps. Sample the original ink
    only after ownership is settled. Keep the paste mask and rebuilt paper intact.
    """
    lines = np.zeros(paste.shape, np.uint8)
    owned = np.zeros(paste.shape, bool)
    for center, (w, h), angle in rects:
        height = min(w, h)
        if not (8 <= height <= 30 and max(w, h) >= 1.4 * height):
            continue
        pad = 0.5 * height
        box = cv2.boxPoints((center, (w + pad, h + pad), angle)) / scale
        cv2.fillConvexPoly(lines, np.rint(box).astype(np.int32), 1)
    _, groups, boxes, _ = cv2.connectedComponentsWithStats(lines)
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if area < 150 or w * h * scale ** 2 > 120000:
            continue
        sl = np.s_[y:y + h, x:x + w]
        use = (groups[sl] == i) & paste[sl]
        if not use.any():
            continue
        before = cv2.cvtColor(guide[sl], cv2.COLOR_BGR2GRAY)
        original = cv2.cvtColor(raw[sl], cv2.COLOR_BGR2GRAY)
        # Require whole, high-contrast glyphs on light paper. Exclude clipped
        # strokes, art running out of the box and ink moved by an edge slide.
        n, labels, stats, _ = cv2.connectedComponentsWithStats((before < 128).astype(np.uint8))
        left, top, width, height, size = stats.T
        inside = np.bincount(labels[use & (original < 160)], minlength=n)
        glyph = (inside >= 0.9 * size) & (size >= 6) & (height * scale <= 33) & (width * scale <= 48)
        glyph &= (left > 1) & (top > 1) & (left + width < w - 1) & (top + height < h - 1)
        glyph[0] = False
        if np.count_nonzero(glyph & (height * scale >= 6)) < 2:
            continue
        ink = glyph[labels]
        kernel = np.ones((3, 3), np.uint8)
        inner = cv2.dilate(ink.astype(np.uint8), kernel)
        edge = cv2.dilate(inner, kernel) > 0
        # Measure the paper beyond the first antialiased pixel.
        rim = edge & (inner == 0) & (labels == 0)
        if not rim.any() or (before[rim] > 225).mean() < 0.9:
            continue
        if np.ptp(raw[sl][edge], axis=1).max() > CO_CHROMA:
            continue
        sample = None
        if en is not None and os.environ.get("MT_SMALL_PRINT", "1") != "0":
            # Anime upscalers turn stipple behind an effect into a grey blob.
            # Use the crop model only when the pixels outside the confirmed
            # glyphs are genuinely flat, such as a speech balloon. Text over
            # screentone keeps the aligned native English pixels instead.
            context = raw[sl][~use]
            flat = float(np.mean((context > 225) | (context < 40))) if context.size else 0.0
            if flat >= SR_FLAT:
                sample = _sample_print(en, Wf, shifts, x, y, w, h, "animevideov3")
        if sample is None:
            smooth = original
        else:
            smooth = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
            # Keep the original contours if the model invents or drops a stroke.
            # A stray mark near one glyph shouldn't soften an entire paragraph.
            changed = ((smooth < 100) & (cv2.erode(original, kernel) > 160)) | (
                       (original < 100) & (cv2.erode(smooth, kernel) > 160))
            changed &= edge & use
            if changed.any():
                near = cv2.dilate(changed.astype(np.uint8), kernel, iterations=2) > 0
                rejected = np.bincount(labels[near & ink], minlength=n) > 0
                fallback = cv2.dilate(rejected[labels].astype(np.uint8), kernel, iterations=2) > 0
                smooth[fallback | changed] = original[fallback | changed]
        take = use & edge & (ink | (labels == 0))
        # Preserve the English scan's coverage. The global levels LUT expands
        # antialiased strokes and can merge neighboring letters at this scale.
        guide[sl][take] = smooth[take, None]
        owned[sl][take] = True
    return owned


def clipped_notice(source, en, affine, words, source_words):
    """Fit a clipped stack of small print between corresponding vertical rules."""
    if not source_words or not words or abs(affine[1, 0]) > .003:
        return None
    H, W = source.shape
    rows = en_src_boxes([words], [affine])
    small = [(x,y,w,h) for x,y,w,h,t in rows if len(norm_text(t)) >= 5
             and w < .006*H*len(norm_text(t)) and abs(y) < .04*H]
    for cx, cy, width, height in small:
        if cy >= .35*height or cy < -height or not .007*H < height < .018*H:
            continue
        group = [(x,y,w,h) for x,y,w,h in small if abs(x-cx) < 1.25*width]
        if len({round(y/height) for _,y,_,_ in group}) < 3:
            continue
        reach = round(max(y+.5*h for x,y,w,h in group) + height*2.5)
        if reach < 4*height:
            continue
        columns = np.flatnonzero((source[:reach] < 140).mean(axis=0) > .77)
        left = columns[columns < cx-.52*width]
        right = columns[columns > cx+.52*width]
        if not len(left) or not len(right):
            continue
        x0, x1 = int(left[-1])+3, int(right[0])-3
        if not 1.2*width < x1-x0 < 2.7*width:
            continue
        if len({norm_text(b['text']) for b in source_words if x0 <= b['x'] <= x1
                and b['y'] < reach and len(norm_text(b['text'])) >= 5}) < 3:
            continue
        u, v = [round(affine[0,0]*x + affine[0,2]) for x in (x0,x1)]
        bottom = round(affine[1,1]*reach+affine[1,2])
        if u < 5 or v+5 >= en.shape[1] or bottom >= len(en):
            continue
        g = en[:bottom,:,0]
        if any((g[:,a-3:a+4] < 160).mean(axis=0).max() < .75 for a in (u,v)):
            continue
        # Start just below the printed top rule and finish on shared
        # white paper, so neither cuts a line of type or touches the frame.
        start = np.flatnonzero((g[:round(affine[1,2]),u:v] < 160).mean(axis=1) > .8)
        if not len(start):
            continue
        top = int(start[-1])+2
        for end in range(round(reach-1.9*height), reach):
            last = round(affine[1,1]*end+affine[1,2])
            if last >= bottom or not affine[1,1] < (last-top)/end < 1.2*affine[1,1]:
                continue
            if (source[end-1:end+1,x0:x1] < 180).mean() < .015 and (g[last-1:last+1,u:v] < 180).mean() < .015:
                return (x0, x1, end), (u, v, top, last)
    return None


def repeat_notice(en, bounds, words, editions, size):
    """Find a larger printing of the same notice using text anchors and pixel agreement."""
    u, r, top, last = bounds
    def center(b):
        return b["x"]+b["w"]/2, b["y"]+b["h"]/2
    def anchors(rows):
        return {norm_text(b["text"]): b for b in rows if len(norm_text(b["text"])) >= 5}

    local = anchors(b for b in words if u <= center(b)[0] < r and top <= center(b)[1] < last)
    low = en[top:last, u:r, 0]
    h, w = low.shape
    for path, rows in editions:
        other = anchors(rows)
        keys = sorted(local.keys() & other.keys())
        if len(keys) < 3:
            continue
        xy = np.float32([center(local[t]) for t in keys]) - [u, top]
        ref = np.float32([center(other[t]) for t in keys])
        scale = np.median([other[t]["w"]/local[t]["w"] for t in keys])
        if not 1.45 <= scale <= 4 or np.ptp(xy[:, 1]) < .35*h:
            continue
        origin = np.median(ref-scale*xy, axis=0)
        if np.max(np.abs(ref-scale*xy-origin)) > .08*scale*h:
            continue
        gray = read(path)[:, :, 0].copy()
        warp = np.float32([[scale, 0, origin[0]], [0, scale, origin[1]]])
        try:
            score, warp = native.align(low.copy(), gray, warp, cv2.MOTION_AFFINE,
                                               (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-5),
                                               None, 3)
        except cv2.error:
            continue
        if score < .88 or np.max(np.abs(warp[:, :2]/scale - np.eye(2))) > .09:
            continue
        corners = np.float32([[0,0],[w,0],[0,h],[w,h]]) @ warp[:, :2].T + warp[:, 2]
        if (corners < 1).any() or (corners >= np.array(gray.shape[::-1])-1).any():
            continue
        # Check individual blocks, especially fine print below the header.
        mat = warp.copy()
        mat[:, :2] *= np.float32([w/size[0], h/size[1]])
        mat[:, 2] += (mat[:, :2].sum(1)-warp[:, :2].sum(1))*.5
        high = cv2.warpAffine(gray, mat, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        small = cv2.resize(high, (w,h), interpolation=cv2.INTER_AREA)
        a, b = [cv2.GaussianBlur(z, (3,3), .65) for z in (low, small)]
        checks = []
        for yy in np.array_split(np.arange(h), 3):
            for xx in np.array_split(np.arange(w), 2):
                sl = np.ix_(yy, xx)
                if a[sl].std() > 15 or b[sl].std() > 15:
                    checks.append(cv2.matchTemplate(a[sl], b[sl], cv2.TM_CCOEFF_NORMED)[0,0])
        if len(checks) >= 4 and min(checks) >= .94:
            # Use the larger independent OCR reading only when the same
            # row occupies the same position and has matching dimensions.
            readings = {}
            for b in words:
                xy = np.array(center(b)) - [u, top]
                if not (0 <= xy[0] < w and 0 <= xy[1] < h):
                    continue
                pos = warp[:, :2] @ xy + warp[:, 2]
                matches = {p['text'] for p in rows
                           if np.linalg.norm(pos-center(p)) < .4*scale*b['h']
                           and .85*scale*b['w'] < p['w'] < 1.15*scale*b['w']
                           and .72*scale*b['h'] < p['h'] < 1.28*scale*b['h']
                           and norm_text(p['text'])[:4] == norm_text(b['text'])[:4]}
                if len(matches) == 1:
                    readings[id(b)] = matches.pop()
            return cv2.cvtColor(high, cv2.COLOR_GRAY2BGR), readings
    return None


def document_labels(words, affine, shape):
    """Narrow lines in a dense group of diagram labels, in output coordinates."""
    rows = [(w, b) for w, b in zip(words, en_src_boxes([words], [affine]))
            if len(norm_text(b[4])) >= 4 and b[2] < .006 * shape[0] * len(norm_text(b[4]))]
    if len({norm_text(b[4]) for w, b in rows}) < 3:
        return None
    mask = np.zeros(shape, np.uint8)
    for word, (x, y, w, h, text) in zip(words, en_src_boxes([words], [affine])):
        if len(norm_text(text)) < 4 or w > .009 * shape[0] * len(norm_text(text)):
            continue
        if not any(abs(x-u) < .6*(w+a) and abs(y-v) < 4*max(b,h) for _,(u,v,a,b,_) in rows):
            continue
        rect = ((x, y), (w + .5*h, 1.5*h), float(np.degrees(word.get("r", 0))))
        cv2.fillConvexPoly(mask, cv2.boxPoints(rect).astype(np.int32), 1)
    return mask > 0


def angled_lettering(en_words, Wf, src_words, shape):
    """Small signs and asides share a baseline angle in both editions.

    A short word on a sign can look like an isolated effect. Require a matching
    translated phrase, then include its other rows with the same slant.
    """
    region = np.zeros(shape, np.uint8)
    if not en_words or not src_words:
        return region > 0, set()
    rows = []
    for word, (x, y, w, h, text) in zip(en_words, en_src_boxes([en_words], [Wf])):
        ang = float(np.degrees(word.get("r", 0)))
        if not (5 <= abs(ang) <= 35 and 0.75 * h < w and h < 0.025 * shape[0]):
            continue
        if _only_name(text) or _repeated_sfx(text) or len(_label_tok(text)) < 3:
            continue
        rows.append((x, y, w, h, ang, word))
    def phrase(text):
        return len(re.findall(r"[A-Za-zÀ-ÿ]{2,}", text)) >= 2 and not _repeated_sfx(text)

    anchors = []
    for row in rows:
        x, y, w, h, ang, word = row
        for b in src_words:
            if not (0.5 * h < b["h"] < 2.2 * h and abs(np.degrees(b.get("r", 0)) - ang) < 10):
                continue
            if abs(b["x"] + b["w"] / 2 - x) > 0.4 * w or abs(b["y"] + b["h"] / 2 - y) > 1.25 * h:
                continue
            compound = re.search(r"[A-Za-z]{3,}-[A-Za-z]{2,}", word["text"]) and len(b["text"]) >= 7
            if not (phrase(b["text"]) or phrase(word["text"]) or compound) or _same_word(b["text"], word["text"]):
                continue
            if not (_only_name(b["text"]) or _repeated_sfx(b["text"])):
                anchors.append(row)
                break
    selected = set()
    for x, y, w, h, ang, word in rows:
        near = any(abs(x - u) < 0.55 * max(w, width) and abs(y - v) < 2.3 * max(h, height)
                   and abs(a - ang) < 6 for u, v, width, height, a, _ in anchors)
        # At a cropped edge both OCR passes may only see the first half of a word.
        edge = (y + h > shape[0] and len(_label_tok(word["text"])) >= 5
                and any(abs(x - u) < 6 * h and abs(y - v) < 2 * h and abs(a - ang) < 12
                        for u, v, _, _, a, _ in anchors))
        if near or edge:
            rect = ((x, y), (w + (1.3 if edge else 0.45) * h, 1.55 * h), ang)
            cv2.fillConvexPoly(region, np.rint(cv2.boxPoints(rect)).astype(np.int32), 1)
            if edge:
                # A slanted box ends above the bottom at one side. Cover the
                # old line all the way to the page edge, across its full width.
                left, right = int(x - w / 2 - h * 0.45), int(x + w / 2 + h * 0.45)
                region[int(y):, max(0, left):right] = 1
            selected.add(id(word))
    return region > 0, selected


def extend_cut_lines(guide, valid, region):
    """Continue a cropped lettering block to the paper edge if the source is taller.

    Only compress the sampling coordinates inside the block's final two line
    heights. Never repeat the last row of letters or stretch the rest of the page.
    """
    if not region[-1].any():
        return
    height = len(region)
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
    for idx in np.unique(labels[-1]):
        if idx == 0:
            continue
        x, y, w, h, _ = boxes[idx]
        sl = np.s_[y:, x:x + w]
        available = valid[sl] > 0
        ends = np.argmax(available[::-1], axis=0)
        if ends.min() < 1 or ends.max() > min(0.5 * h, 0.015 * height) or not available[0].all():
            continue
        pad = int(ends.max()) + 2
        if h - pad < 12 or not (guide[sl][h - pad - 2:h - pad + 1] < 100).any():
            continue
        band = labels[sl] == idx
        stretched = cv2.resize(guide[sl][:-pad], (w, h), interpolation=cv2.INTER_CUBIC)
        guide[sl][band] = stretched[band]
        valid[sl][band] = 255


def en_sfx_labels(keep, text, en_words, Wf, core=None, src_words=None, *, repeated_labels=(), page=None,
                  paired=(), displaced=None, label_only=None):
    """keep plus the English page's own small sound-effect labels next to a kept effect: the
    English edition leaves the Japanese effect in the art and letters its translation beside it,
    which would print the effect twice. en_words: Lens lines in EN px; Wf maps source px to EN px.
    paired: source-px boxes of the English label groups sfx_keep paired with a kept source label
    through their common drawn effect; those go even stacked and no lone word of the page.
    Returns the masks and the identities of the English OCR reads whose ink must be erased.
    displaced receives labels over a relocated credit. Neither edition's ink belongs there."""
    if not en_words or not keep.any():
        return keep, np.zeros_like(keep), np.zeros_like(keep), np.zeros_like(keep), set()
    inv = cv2.invertAffineTransform(Wf)
    sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
    H, W = keep.shape
    out = keep.astype(np.uint8)
    en_text = np.zeros((H, W), np.uint8)
    # labels are lettered at dialogue size on KB140 (12-14 px EN), so size can't tell them apart:
    # a label is one uncommon word with no sentence punctuation, standing alone near a kept effect
    cands, dia = [], []
    weak = set()  # stacked label words: labels only right beside a kept effect
    # lines of a paragraph (2+ stacked lines): a bubble's English dialogue, which a kept effect's
    # margin never cuts into
    en_para = np.zeros((H, W), np.uint8)
    lbox = lambda w: cv2.boxPoints((tuple(inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])),
                                    (w["w"] * sc, w["h"] * sc), float(np.degrees(w.get("r", 0))))).astype(np.int32)
    stk = lambda w, o: (o is not w and 0.5 * w["h"] < abs((o["y"] + o["h"] / 2) - (w["y"] + w["h"] / 2)) < 2.6 * min(w["h"], o["h"])
                        and 0.7 * w["h"] < o["h"] < 1.4 * w["h"]
                        and min(o["x"] + o["w"], w["x"] + w["w"]) - max(o["x"], w["x"]) > 0.3 * min(o["w"], w["w"]))
    pl = [w for w in en_words if re.sub(r"[^A-Za-z]", "", w["text"]) and any(stk(w, o) for o in en_words)]
    # paragraphs: lines chained by stacking (union-find)
    par = list(range(len(pl)))
    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for a in range(len(pl)):
        for b in range(a + 1, len(pl)):
            if stk(pl[a], pl[b]) or stk(pl[b], pl[a]):
                par[root(a)] = root(b)
    groups = {}
    for i, w in enumerate(pl):
        groups.setdefault(root(i), []).append(w)
    en_sfx_labels.groups = list(groups.values())  # (diagnostics)
    source_owner = set()
    # a label repeats for a repeated effect (ドン ドン / "DOOM"): a stacked word spelt like a lone
    # label on the page is a label too, stacked only on a misread of the art ("DOOM A" / "AN")
    lone_w = {_label_tok(w["text"]).upper() for w in _en_lone(en_words)}
    parts = {p_ for t in lone_w for p_ in re.split(r"[^A-Z]+", t) if len(p_) >= 3} | \
        {p_ for w in _en_lone(en_words) for p_ in re.split(r"[^A-Z]+", w["text"].upper()) if len(p_) >= 3}
    # a line of nothing but the page's label words ("DOOM CLAK-CLAK", misread "DOONM") or
    # letters off the art is labels, not dialogue
    lab_p = lambda p_: any(p_ == q or _same_word(p_, q) or _piece(p_, q) for q in parts)
    # A paired repeated label can have other rows of the same sound beside the effect.
    repeated = [w for w in en_words if _repeated_sfx(w["text"]) in repeated_labels]
    nearby_repeats = set()
    distance_to_keep = None
    if repeated:
        distance_to_keep = cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 5)
        for w in repeated:
            x, y = lbox(w).mean(axis=0).astype(int)
            if 0 <= x < W and 0 <= y < H and distance_to_keep[y, x] < max(40.0, min(4 * w["h"] * sc, 100.0)):
                nearby_repeats.add(id(w))

    def label_ish(w):
        if id(w) in nearby_repeats:
            return True
        t = w["text"]
        tokens = re.findall(r"[A-Z]+", t.upper())
        return any(len(p) >= 3 for p in tokens) and all(len(p) <= 2 or lab_p(p) for p in tokens) \
            and not re.search(r"[.,?;:]\s*$", t)
    noise = lambda t: len(re.sub(r"[^A-Za-z]", "", t)) <= 2

    # A source effect can contain a short English label while the rest of the English
    # OCR group is ordinary speech (the Portuguese ``ZUN SHAKA!`` beside English
    # ``SHAKA, HEY / YOYO!``).  Give that attached OCR group to the source owner.
    # Use the source keep margin rather than only ``core`` because the two editions can
    # put the repeated source rows a few pixels apart.
    def source_subword(w):
        tok = re.sub(r"[^A-Z]", "", w["text"].upper())
        if len(tok) < 3 or " " in w["text"] or not src_words:
            return False
        poly = lbox(w)
        for b in src_words:
            src = re.sub(r"[^A-Z]", "", b["text"].upper())
            parts = re.findall(r"[A-Z]+", b["text"].upper())
            if tok == src or tok not in src or len(parts) < 2 or any(p in _COMMON or p == "HEY" for p in parts):
                continue
            source_poly = cv2.boxPoints(((b["x"] + b["w"] / 2,
                                          b["y"] + b["h"] / 2),
                                         (b["w"], b["h"]),
                                         float(np.degrees(b.get("r", 0))))).astype(np.float32)
            if cv2.intersectConvexConvex(poly.astype(np.float32), source_poly)[0] <= 0:
                continue
            x0, y0 = np.maximum(poly.min(axis=0), 0)
            x1, y1 = np.minimum(poly.max(axis=0) + 1, (W, H))
            local = np.zeros((int(y1 - y0), int(x1 - x0)), np.uint8)
            cv2.fillPoly(local, [poly - (x0, y0)], 1)
            sl = np.s_[int(y0):int(y1), int(x0):int(x1)]
            if (keep[sl] & (local > 0)).any() or (core is not None and (core[sl] & (local > 0)).any()):
                return True
        return False

    def in_paired(w):
        cx, cy = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
        return any(x0 - 0.5 * w["h"] * sc <= cx <= x1 + 0.5 * w["h"] * sc
                   and y0 - 0.5 * w["h"] * sc <= cy <= y1 + 0.5 * w["h"] * sc
                   for x0, y0, x1, y1 in paired)

    for ws_ in groups.values():
        source_words = [w for w in ws_ if source_subword(w)]
        if source_words:
            source_owner.update(id(w) for w in ws_)
        # (a stack of labels, "DOOM" / "DOOM" by a column of ドン, or a label over a misread of
        # the art, is no paragraph)
        if all(label_ish(w) or noise(w["text"]) for w in ws_ if id(w) not in source_owner) and \
                any(label_ish(w) for w in ws_ if id(w) not in source_owner):
            continue
        # (nor is a label the source letters a label of its own, two rows by the same kana)
        if all(in_paired(w) for w in ws_ if id(w) not in source_owner):
            continue
        m_ = np.zeros((H, W), np.uint8)
        for w in ws_:
            if id(w) in source_owner:
                continue
            cv2.fillPoly(m_, [lbox(w)], 1)
        if not m_.any():
            continue
        # a paragraph is protected whole or not at all: one that covers a kept effect's own letters
        # is the English for a bubble the source keeps ("UKYA KYA KYA!!" / "OOK! ACK ACK"), so it goes
        if core is not None and (core & (m_ > 0)).any():
            if os.environ.get("MT_DBG"):
                print("para over kept", [w["text"] for w in ws_])
            continue
        en_para |= m_
    drawn_out = set()
    for w in en_words:
        tok = _label_tok(w["text"])
        cx, cy = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
        if not (0 <= cx < W and 0 <= cy < H):
            continue
        # (an English label paired with a kept source label through the same drawn effect: the
        # rows are a label whatever their stack and their closing dots)
        forced = any(x0 - 0.5 * w["h"] * sc <= cx <= x1 + 0.5 * w["h"] * sc
                     and y0 - 0.5 * w["h"] * sc <= cy <= y1 + 0.5 * w["h"] * sc
                     for x0, y0, x1, y1 in paired)
        stop = re.search(r"[.,?;:-]\s*$", w["text"])
        # Lens can read a label's ellipsis as a period. A steep, drawn-out word beside a
        # kept effect ("ZRRRP.") can still be its label.
        if (stop and stop[0].startswith(".") and not text[int(cy), int(cx)]
                and abs(np.sin(w.get("r", 0))) > 0.5
                and re.fullmatch(r"[A-Z]*([A-Z])\1{2,}[A-Z]*\.+\s*", w["text"].upper())):
            if distance_to_keep is None:
                distance_to_keep = cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 5)
            if distance_to_keep[int(cy), int(cx)] < max(40.0, min(4 * w["h"] * sc, 100.0)):
                stop = None
        # A lone sound trailing off or broken in two ("RMMBB..." by the source's "GOOHM...", "DAN-"
        # beside its "DANDON") is a label too, though a sentence's punctuation ends it: a rare word
        # with a held letter right beside a kept effect, or a piece of a source effect's word nearby
        lt_ = re.sub(r"[^A-Z]", "", w["text"].upper())
        if (stop and stop[0] in ".-" and " " not in tok and len(lt_) >= 3 and tok.upper() not in _COMMON
                and not text[int(cy), int(cx)]):
            if distance_to_keep is None:
                distance_to_keep = cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 5)
            held = stop[0] == "." and re.search(r"([A-Z])\1", lt_) and \
                distance_to_keep[int(cy), int(cx)] < max(40.0, min(4 * w["h"] * sc, 100.0))
            piece = any(lt_ in re.sub(r"[^A-Z]", "", b["text"].upper()) and len(b["text"].split()) == 1
                        and cv2.pointPolygonTest(cv2.boxPoints(((b["x"] + b["w"] / 2, b["y"] + b["h"] / 2), (b["w"], b["h"]),
                                                                float(np.degrees(b.get("r", 0))))).astype(np.float32),
                                                 (float(cx), float(cy)), True) > -4 * w["h"] * sc
                        for b in (src_words or []))
            if held or piece:
                stop = None
        # Drawn-out labels with an ellipsis can sit above a much larger
        # tilted redraw. Keep punctuation on ordinary spoken words.
        if (stop and w["text"].endswith("...") and re.search(r"([A-Z])\1", tok)
                and not _likely_english_dialogue(w["text"]) and any(
                    abs(b.get("r", 0)) > .25 and b["h"] > 2*w["h"]*sc
                    and abs(b["x"] + b["w"]/2-cx) < b["w"]/2
                    and abs(b["y"] + b["h"]/2-cy) < 1.6*b["h"]
                    and keep[int(b["y"]+b["h"]/2), int(b["x"]+b["w"]/2)]
                    for b in src_words or () if 0 <= b["x"] + b["w"]/2 < W and 0 <= b["y"] + b["h"]/2 < H)):
            drawn_out.add(id(w))
            stop = None
        if id(w) not in source_owner and not forced and \
                (not tok or (" " in tok and not label_ish(w)) or tok.upper() in _COMMON | _COMMON_EN_DIALOGUE or stop):
            if tok:  # English dialogue: whatever touches it is pasted as usual
                dia.append(w)
                cv2.fillPoly(en_text, [cv2.boxPoints(((cx, cy), (w["w"] * sc, w["h"] * sc),
                                                      float(np.degrees(w.get("r", 0))))).astype(np.int32)], 1)
            continue
        # a label stands alone; a word stacked in a column of lines is dialogue ("REGEN-ERATIVE")
        # (a lone letter under it is a misread of the art, "C" under "FWOOO" on OP 1199 p2)
        stacked = any(o is not w and not _kana_misread(o["text"]) and not noise(o["text"])
                      and 0.5 * w["h"] < abs((o["y"] + o["h"] / 2) - (w["y"] + w["h"] / 2)) < 2.6 * w["h"]
                      and min(o["x"] + o["w"], w["x"] + w["w"]) - max(o["x"], w["x"]) > 0.3 * min(o["w"], w["w"])
                      for o in en_words)
        if id(w) not in source_owner and not forced and \
                (len(tok) < 2 or (stacked and not label_ish(w) and not source_subword(w))):
            dia.append(w)
            # a paragraph's line Lens boxed too tall, run on into a label beside it ("REGEN-" read
            # with "BLUB"), stacked on a kept paragraph's line: it is still the paragraph's
            mid = lambda o: tuple(np.clip((inv @ np.array([o["x"] + o["w"] / 2, o["y"] + o["h"] / 2, 1.0])).astype(int),
                                          0, [W - 1, H - 1]))
            nb = [o for o in en_words if o is not w and 0.5 * w["h"] < abs((o["y"] + o["h"] / 2) - (w["y"] + w["h"] / 2)) < 2.6 * w["h"]
                  and min(o["x"] + o["w"], w["x"] + w["w"]) - max(o["x"], w["x"]) > 0.3 * min(o["w"], w["w"])]
            above = [o for o in nb if o["y"] < w["y"] and en_para[mid(o)[1], mid(o)[0]]]
            below = [o for o in nb if o["y"] > w["y"] and en_para[mid(o)[1], mid(o)[0]]]
            if len(tok) >= 2 and (above or below):
                m_ = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m_, [lbox(w)], 1)
                if core is None or not (core & (m_ > 0)).any():
                    en_para |= m_
            continue
        if stacked and not forced:
            weak.add(id(w))
        # Lens reads a line several times: one candidate per place
        dup = next((c for c in cands if np.hypot(c[0] - cx, c[1] - cy) < 1.5 * w["h"] * sc), None)
        if dup is not None:
            dup[2].append(w)
        else:
            cands.append((cx, cy, [w]))
    # a misread of a dialogue line ("DAMNI" for the stacked "DAMN!") is that line, not a label
    inbox = lambda w, x, y: abs(x - w["x"] - w["w"] / 2) < w["w"] / 2 + 2 and abs(y - w["y"] - w["h"] / 2) < w["h"] / 2 + 2
    # (a read of the same word, "ONK" of "GTONK", is that label read again, not a dialogue line)
    cands = [c for c in cands
             if not any(inbox(o, c[2][0]["x"] + c[2][0]["w"] / 2, c[2][0]["y"] + c[2][0]["h"] / 2)
                        and not any(_piece(o["text"], w["text"]) for w in c[2])
                        and not any(id(w) in source_owner for w in c[2]) for o in dia)]
    erase = np.zeros((H, W), np.uint8)
    erased_words = set()
    if not cands:
        return keep, en_text > 0, erase > 0, en_para > 0, erased_words
    n, lab = cv2.connectedComponents(keep.astype(np.uint8))
    # Each component's distance map serves every label on the page.
    xs, ys = np.asarray([(int(x), int(y)) for x, y, _ in cands]).T
    d = np.empty((len(cands), n - 1), np.float32)
    for c in range(1, n):
        d[:, c-1] = cv2.distanceTransform((lab != c).astype(np.uint8), cv2.DIST_L2, 5)[ys, xs]
    take = set()
    # right next to an effect (labels measured 0-69 px from theirs)
    for i, (cx, cy, ws) in enumerate(cands):
        if d[i].min() < max(40.0, min(4 * ws[0]["h"] * sc, 100.0)):
            take.add(i)
    # Bound association by a single leaf, even on a double-page spread.
    reach = .2 * min(W, .72 * H)
    # an effect with no label beside it takes the nearest free one within a fifth of the page:
    # the two editions label the same Japanese effect at different ends ("BLOM" by お, "GONG" by ご)
    matched = {int(d[i].argmin()) for i in take}
    for c in range(n - 1):
        if c in matched:
            continue
        free = [i for i in range(len(cands)) if i not in take and d[i, c] < reach]
        if free:
            take.add(min(free, key=lambda i: d[i, c]))
    # a repeated effect (ドン ドン) has its label repeated: the same word as a label taken, near a
    # kept effect, is one too (two kept "DON" whose boxes merged claim only one label above)
    norm = lambda i: re.sub(r"[^A-Z]", "", cands[i][2][0]["text"].upper())
    words_taken = {norm(i) for i in take}
    for i in range(len(cands)):
        if i not in take and norm(i) in words_taken and d[i].min() < reach:
            take.add(i)
    # A similar spelling is supporting evidence only for a local match.
    # Another panel can repeat the same sound without a translated label.
    def source_component(b):
        return lab[min(int(b["y"] + b["h"] / 2), H - 1), min(int(b["x"] + b["w"] / 2), W - 1)]

    kept_src = [b for b in (src_words or []) if source_component(b)]
    lettered_components = {source_component(b) for b in kept_src}
    def source_owner_neighbor(i):
        """A vowel-free OCR fragment can be a kana misread beside source-owned lettering."""
        token = re.sub(r"[^A-Z]", "", cands[i][2][0]["text"].upper())
        if len(token) < 3 or re.search(r"[AEIOU]", token):
            return None
        cx, cy, ws = cands[i]
        reach = max(1.5 * ws[0]["h"] * sc, 12.0)
        matches = []
        for b in kept_src:
            x0, y0 = b["x"] - reach, b["y"] - reach
            x1, y1 = b["x"] + b["w"] + reach, b["y"] + b["h"] + reach
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                matches.append(b)
        return max(matches, key=lambda b: b["w"] * b["h"], default=None)
    for i in range(len(cands)):
        if i not in take and d[i].min() < reach and any(
                _same_word(b["text"], cands[i][2][0]["text"]) for b in kept_src):
            take.add(i)
    # (or a piece of a kept effect's sound nearby: "AA" by あああ, whose big "A A A" Lens did not
    # read in the source, beside its "GYAAA")
    lt2 = lambda t: re.sub(r"[^A-Z]", "", t.upper())
    for i in range(len(cands)):
        c_ = lt2(cands[i][2][0]["text"])
        if i not in take and len(c_) >= 2 and d[i].min() < reach \
                and any(c_ in lt2(b["text"]) for b in kept_src):
            take.add(i)
    if os.environ.get("MT_DBG"):
        for i, (cx, cy, ws) in enumerate(cands):
            print("cand", repr(ws[0]["text"]), int(cx), int(cy), "d %.0f" % d[i].min(), "take", i in take)
    # (a stack of label words far from any kept effect is the English page's own effect where the
    # source drew none: "RMB / RMB" by ゴゴ, which the Portuguese edition left out)
    take = {i for i in take if not all(id(w) in weak for w in cands[i][2])
            or d[i].min() < max(40.0, min(4 * cands[i][2][0]["h"] * sc, 100.0))}
    # An English label paired with a kept source label through their common drawn effect goes
    # wherever the editions put it round that effect, even two rows up ("RIIIIP." / "THROB").
    for i, (cx, cy, ws) in enumerate(cands):
        if any(x0 - 0.5 * ws[0]["h"] * sc <= cx <= x1 + 0.5 * ws[0]["h"] * sc
               and y0 - 0.5 * ws[0]["h"] * sc <= cy <= y1 + 0.5 * ws[0]["h"] * sc
               for x0, y0, x1, y1 in paired):
            take.add(i)
    # An English effect on solid ink where the source drew none goes in as its English label
    # alone: the Japanese effect lettered beside it is the English page's art, white-edged on the
    # black, which the lettering mask cuts in half ("RMB" stays on Kagurabachi's black hair, its
    # ゴ does not). The source's print stays round the label, short of the source's own dialogue
    talk_ = cv2.dilate(text.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    for i in range(len(cands)):
        if i in take:
            continue
        cx, cy, ws = cands[i]
        lab_ = np.zeros((H, W), np.uint8)
        # (the tightest read of it: Lens also reads the label with a stroke of the effect beside
        # it as a stray letter, "RMB J", whose box holds that stroke)
        cv2.fillPoly(lab_, [lbox(min(ws, key=lambda w: (re.sub(r"[^A-Za-z]", "", w["text"]) != _label_tok(w["text"]).replace(" ", ""),
                                                        w["w"] * w["h"])))], 1)
        # (only where the source letters nothing at the label's spot: a source word there is its
        # own lettering of that sound or that bubble, "PUFFF!!", "LOKIIII")
        if any(cv2.pointPolygonTest(cv2.boxPoints(((b["x"] + b["w"] / 2, b["y"] + b["h"] / 2), (b["w"], b["h"]),
                                                   float(np.degrees(b.get("r", 0))))).astype(np.float32),
                                    (float(cx), float(cy)), True) > -max(b["h"], ws[0]["h"] * sc)
               for b in (src_words or [])):
            continue
        if page is None or np.median(page[lbox(ws[0])[:, 1].clip(0, H - 1).min():lbox(ws[0])[:, 1].clip(0, H - 1).max() + 1,
                                         lbox(ws[0])[:, 0].clip(0, W - 1).min():lbox(ws[0])[:, 0].clip(0, W - 1).max() + 1]) > 60:
            continue
        hh = max(3, int(ws[0]["h"] * sc))
        # (Lens's box is tight: a few px more hold the label's own outline, not the effect beside it)
        lab_ = cv2.dilate(lab_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        r_ = int(3.5 * hh)
        ring = cv2.dilate(lab_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2)) > 0
        ring &= ~(lab_ > 0) & ~talk_ & ~(en_para > 0)
        out[ring] = 1
        en_para |= lab_
        if label_only is not None:
            label_only.update(id(w) for w in ws)
        if os.environ.get("MT_DBG"):
            print("label only", repr(ws[0]["text"]), int(cx), int(cy), "ring", int(ring.sum()))
    def relocated_line(b):
        terms = set(re.findall(r"[A-Z]{3,}", b["text"].upper()))
        if len(terms) < 2:
            return False
        bx, by = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
        return any(terms == set(re.findall(r"[A-Z]{3,}", label.upper()))
                   and max(b["h"], h) < np.hypot(x - bx, y - by) < 4 * max(b["h"], h)
                   for x, y, h, label in en_src_lines([en_words], [Wf]))

    for i in sorted(take):
        cx, cy, ws = cands[i]
        source_owner_line = source_owner_neighbor(i)
        if source_owner_line is not None:
            # Keep the complete source line. Its OCR box can be much taller than the
            # short donor fragment that Lens read beside it.
            b = source_owner_line
            m = max(4, int(0.15 * min(b["w"], b["h"])))
            cv2.fillPoly(erase, [cv2.boxPoints(((b["x"] + b["w"] / 2, b["y"] + b["h"] / 2),
                                               (b["w"] + 2 * m, b["h"] + 2 * m),
                                               float(np.degrees(b.get("r", 0))))).astype(np.int32)], 1)
            erased_words.update(id(w) for w in ws)
            if os.environ.get("MT_DBG"):
                print("source-owned fragment:", repr(ws[0]["text"]), "over", repr(b["text"]), flush=True)
            continue
        on = [b for b in (src_words or []) if text[int(cy), int(cx)] and cv2.pointPolygonTest(
            cv2.boxPoints(((b["x"] + b["w"] / 2, b["y"] + b["h"] / 2), (b["w"] + 8, b["h"] + 8),
                           float(np.degrees(b.get("r", 0))))).astype(np.float32), (float(cx), float(cy)), False) >= 0]
        if os.environ.get("MT_DBG"):
            print("take", repr(ws[0]["text"]), int(cx), int(cy), "text", bool(text[int(cy), int(cx)]), "on", [b["text"] for b in on])
        # A matching line identifies the source text under the label as already translated
        # ("GONG" lands on the Portuguese credit by the kept "BLOM").
        nearest = int(d[i].argmin())
        # A repetition over a caption is still a label when two other
        # distinct occurrences of that sound have also been paired.
        repeats = []
        for j in sorted(take):
            u, v, group = cands[j]
            if (_label_tok(group[0]["text"]) == _label_tok(ws[0]["text"])
                    and all(np.hypot(u-a, v-b) > ws[0]["h"] * sc for a, b in repeats)):
                repeats.append((u, v))
        relocated = (len(repeats) >= 3 or any(id(w) in drawn_out for w in ws) or
                     (d[i, nearest] < reach and nearest + 1 in lettered_components
                      and any(relocated_line(b) for b in on)))
        # A name in a dialogue balloon can be spelled identically in both
        # editions. Its punctuation belongs to the English speaker.
        if not relocated and any(norm_text(b["text"]) == norm_text(w["text"])
                and re.search(r"[.?!]$", b["text"].strip())
                and b["text"].strip()[-1] != w["text"].strip()[-1] for b in on for w in ws):
            for w in ws:
                cv2.fillPoly(en_text, [cv2.boxPoints(((cx, cy), (w["w"] * sc, w["h"] * sc),
                                                      float(np.degrees(w.get("r", 0))))).astype(np.int32)], 1)
            continue
        if any(re.sub(r"[^A-Z]", "", b["text"].upper()) == norm(i) for b in on):
            # the source letters the same word there ("DORORON"): its own effect, which stays
            for b in on:
                if re.sub(r"[^A-Z]", "", b["text"].upper()) == norm(i):
                    m = max(4, int(0.6 * min(b["w"], b["h"])))
                    cv2.fillPoly(out, [cv2.boxPoints(((b["x"] + b["w"] / 2, b["y"] + b["h"] / 2), (b["w"] + 2 * m, b["h"] + 2 * m),
                                                      float(np.degrees(b.get("r", 0))))).astype(np.int32)], 1)
        elif on and not relocated and not any(id(w) in source_owner for w in ws) \
                and min(max(b["h"], w["h"] * sc) / min(b["h"], w["h"] * sc) for b in on for w in ws) < 1.5:
            # source dialogue of the same size under it ("ESSA NÃO!!" / "DAMN!"): the English
            # line is that bubble's translation, not a label
            for w in ws:
                cv2.fillPoly(en_text, [cv2.boxPoints(((cx, cy), (w["w"] * sc, w["h"] * sc),
                                                      float(np.degrees(w.get("r", 0))))).astype(np.int32)], 1)
            continue
        # (the English version of a word the source keeps in its own lettering, "COLLIER": just
        # the line, a wide margin reaches the next panel's letters)
        lt = lambda t: re.sub(r"[^A-Z]", "", t.upper())
        same_src = any(_same_word(b["text"], w["text"]) or (len(lt(w["text"])) >= 3 and lt(w["text"]) in lt(b["text"]))
                       for b in kept_src for w in ws)
        for w in ws:
            paired_w = in_paired(w)
            owner = any(id(w_) in source_owner for w_ in ws)
            g = (1.5 if owner else 0.4 if same_src or relocated or paired_w else 1.0) * w["h"] * sc
            box = [cv2.boxPoints(((cx, cy), (w["w"] * sc + 2 * g, w["h"] * sc + 2 * g),
                                  float(np.degrees(w.get("r", 0))))).astype(np.int32)]
            # a label lettered over the source's own dialogue (a credit line): the source text
            # there still goes, so the label's ink is erased from the English guide instead
            if text[int(cy), int(cx)]:
                if len(repeats) >= 3 and displaced is not None:
                    cv2.fillPoly(displaced, box, 2)
                else:
                    cv2.fillPoly(displaced if relocated and displaced is not None else erase, box, 1)
            else:
                cv2.fillPoly(out, box, 1)
            erased_words.add(id(w))
    return out > 0, en_text > 0, erase > 0, en_para > 0, erased_words


def drop_sfx(mask, keep, text, en_text=None, en_para=None, en_lines=None):
    """Zero the lettering mask where the source keeps its own sound effect: whole mask components
    that mostly lie on a kept effect and touch no source dialogue, otherwise only the kept area."""
    if not keep.any():
        return mask, np.zeros(mask.shape, bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8))
    out = mask.copy()
    hit_k = np.bincount(lab[keep], minlength=n)
    hit_t = np.bincount(lab[text], minlength=n)
    # anything touching a kept effect and no dialogue (the English page's untranslated Japanese
    # effect the source replaced, its label) goes whole
    # (only its pixels inside a dialogue box stay, so the source's dialogue still goes)
    whole = (hit_k > 0) & (hit_t < 0.2 * st[:, cv2.CC_STAT_AREA])
    whole[0] = False
    # round a kept effect, everything but dialogue goes too: the English page's Japanese effect
    # that the source redrew, and whatever is left of its label
    zone = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))) > 0
    talk = cv2.dilate(text.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    # an English paragraph always goes in, even inside a kept effect's margin (an effect at a
    # bubble's edge, "ZA" of a cut-off "ZAAAM" beside "FORGET ABOUT THE HOUSES!!")
    en_box = cv2.dilate(en_para.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 if en_para is not None \
        else np.zeros(mask.shape, bool)
    # (nor an English line of words round it: the zone is for the English page's Japanese
    # effect and its label, not the dialogue next to a kept effect, "LUFFY?!! THAT'S")
    if en_lines is not None:
        zone &= ~en_lines
    out[((whole[lab] & ~text) | keep | (zone & ~talk)) & ~en_box] = 0
    # what is left of a component on a kept effect sits under source dialogue: it still marks the
    # hole, but its ink is the English page's Japanese effect, never pasted as lettering
    hit = hit_k > 0
    hit[0] = False
    # (only next to the kept effect and well clear of English dialogue: a component can be a
    # whole bubble that merely touches the effect)
    en_talk = cv2.dilate(en_text.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0 if en_text is not None \
        else np.zeros(mask.shape, bool)
    en_talk |= en_box  # (and every English paragraph line, single words included: "FORGET")
    return out, hit[lab] & zone & ~en_talk


def lettered_balloon_interior(gray, en_text, text, source_balloon, seeds, rim):
    """Find closed source balloon paper carrying lettering in both editions."""
    height, width = gray.shape
    _, paper, shapes, _ = cv2.connectedComponentsWithStats((gray > 200).astype(np.uint8), connectivity=4)
    inside = np.zeros_like(source_balloon)
    inset = np.ones((2 * rim + 1, 2 * rim + 1), np.uint8)
    for i in np.unique(paper[seeds]):
        x, y, w, h, area = shapes[i]
        if i == 0 or area < 1000 or x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        sl = np.s_[y:y + h, x:x + w]
        region = (paper[sl] == i).astype(np.uint8)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(region, contours, -1, 1, cv2.FILLED)
        # Both editions letter this paper. Small white pockets in the drawing can touch an OCR box.
        if ((region & en_text[sl]).sum() < 0.09 * area or (region & text[sl]).sum() < 0.07 * area
                or (region & source_balloon[sl]).any()):
            continue
        inside[sl] |= cv2.erode(region, inset, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return inside


def balloon_sfx_exterior(gray, original, mask, keep, text, en_text, en_para, source_balloon):
    """Find the kept effect that shares a difference component with a translated balloon."""
    restore = np.zeros_like(keep)
    if not en_para.any() or not keep.any() or not text.any():
        return restore
    rim = 4
    inside = lettered_balloon_interior(gray, en_para, text, source_balloon, en_para, rim)
    if not inside.any():
        return restore

    # Split the difference mask at the source rim before following the kept effect across the art
    # (the speed lines beside "WHAT'S GOING ON HERE?!" on OP 1198 p7).
    _, outside = cv2.connectedComponents(((original > 0) & ~inside & ~source_balloon).astype(np.uint8))
    near = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fringe = rim + int(LA_GROW + LA_FEATHER)
    feather = np.ones((2 * fringe + 1, 2 * fringe + 1), np.uint8)
    far = cv2.dilate(inside.astype(np.uint8), feather) == 0
    # A strip within the feather can be the same rim a few pixels out of alignment. An exterior
    # connected to a kept effect and still active past it can paste the English edition's kana.
    effect = np.intersect1d(np.unique(outside[near]), np.unique(outside[keep & (mask <= 127)]))
    effect = np.intersect1d(effect, np.unique(outside[far & (mask > 127)]))
    effect = np.setdiff1d(effect, np.unique(outside[en_text | en_para]))
    if len(effect):
        restore = (outside > 0) & np.isin(outside, effect) & ~text
    return restore


def restore_clipped_balloon_paper(out, source, gray, english, original, mask, text, en_text, valid, protected):
    """Clear the clipped lettering and shifted rim around a single short translation."""
    lost = (original > 127) & (mask <= 127) & valid
    if not lost.any() or not text.any() or not en_text.any():
        return
    band = cv2.dilate(text.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    if not (lost & band).any():
        return
    H, W = gray.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray > 200).astype(np.uint8), connectivity=4)
    for i in np.unique(labels[en_text & band]):
        x, y, w, h, area = stats[i]
        if i == 0 or area < 1000 or x == 0 or y == 0 or x + w == W or y + h == H:
            continue
        sl = np.s_[y:y + h, x:x + w]
        room = (labels[sl] == i).astype(np.uint8)
        if not (room & lost[sl] & band[sl]).any():
            continue
        contours, _ = cv2.findContours(room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(room, contours, -1, 1, cv2.FILLED)
        interior = cv2.erode(room, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        line = interior & en_text[sl]
        if not line.any() or (interior & text[sl]).sum() < 1.8 * line.sum():
            continue
        if cv2.connectedComponents(line.astype(np.uint8))[0] != 2:
            continue
        eg = english[sl]
        _, en_labels = cv2.connectedComponents((eg > 220).astype(np.uint8), connectivity=4)
        ids, counts = np.unique(en_labels[line & (eg > 220)], return_counts=True)
        if not len(ids):
            continue
        en_room = (en_labels == ids[counts.argmax()]).astype(np.uint8)
        if (interior & (en_room > 0)).sum() < 0.6 * area:
            continue
        contours, _ = cv2.findContours(en_room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(en_room, contours, -1, 1, cv2.FILLED)
        # The English rim can land inside the source box when the new text is short
        # ("SO..." over "...ENTÃO, É O SEGUINTE."). Its clipped strokes are on source paper.
        output = out[sl]
        ink = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY) < 245
        paper = interior & band[sl] & valid[sl] & ~protected[sl]
        if not (paper & ink & (en_room == 0) & (eg < 150) & (gray[sl] > 245)).any():
            continue
        letters = cv2.dilate((line & (eg < 245)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        repair = paper & ~letters & (cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        # Copy the original paper at the rim to keep its antialiased edge.
        fringe = (labels[sl] == i) & ~interior & band[sl] & valid[sl] & ~protected[sl] & ~letters & ink
        output[repair] = 255
        output[fringe] = source[sl][fringe]
        mask[sl][repair | fringe] = 255


def restore_resized_balloon_paper(out, source, gray, english, lettering, mask, text, en_text, valid, protected):
    """Re-letter closed source balloons with a substantially different English outline."""
    if not text.any() or not en_text.any():
        return
    height, width = gray.shape

    def components(page):
        _, labels, shapes, _ = cv2.connectedComponentsWithStats((page > 220).astype(np.uint8), connectivity=4)
        x, y, w, h, size = shapes.T
        closed = (size >= 1000) & (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
        closed[0] = False
        return labels, shapes, closed

    src_labels, src_shapes, src_closed = components(gray)
    ids = np.unique(src_labels[text & en_text & (mask > 127)])
    candidates = ids[src_closed[ids]]
    if not len(candidates):
        return
    en_labels, en_shapes, en_closed = components(english)
    edge = np.ones((7, 7), np.uint8)
    inset = np.ones((11, 11), np.uint8)
    ocr_fringe = np.ones((17, 17), np.uint8)

    def balloon(labels, label, page, boxes):
        room = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(room, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = max(contours, key=cv2.contourArea)
        cv2.drawContours(room, [outline], -1, 1, cv2.FILLED)
        rim = (cv2.dilate(room, edge) > 0) & (room == 0)
        inside = cv2.erode(room, inset, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        ink = inside & (page < 240)
        # Dark rims and OCR support distinguish smooth speech paper from holes in the art.
        if ((page[rim] < 180).mean() < 0.8 or not ink.any()
                or np.count_nonzero(ink & boxes) < 0.8 * ink.sum()):
            return None, None, None
        return room > 0, inside, ink

    for i in candidates:
        x, y, w, h, _ = src_shapes[i]
        sl = np.s_[y:y + h, x:x + w]
        hits = en_labels[sl][en_text[sl] & (src_labels[sl] == i)]
        ids, counts = np.unique(hits[en_closed[hits]], return_counts=True)
        if not len(ids):
            continue
        j = ids[counts.argmax()]
        ex, ey, ew, eh, _ = en_shapes[j]
        x0, y0 = max(0, min(x, ex) - 6), max(0, min(y, ey) - 6)
        x1, y1 = min(width, max(x + w, ex + ew) + 6), min(height, max(y + h, ey + eh) + 6)
        sl = np.s_[y0:y1, x0:x1]
        src, inside, _ = balloon(src_labels[sl], i, gray[sl], text[sl])
        eng, eng_inside, ink = balloon(en_labels[sl], j, english[sl], en_text[sl])
        if src is None or eng is None:
            continue
        # The smaller rim should lie almost wholly inside the larger one (ordinary alignment
        # shifts move the two contours by a few pixels and leave their areas about equal).
        common = np.count_nonzero(src & eng)
        smaller, larger = sorted((src.sum(), eng.sum()))
        if common < 0.95 * smaller or smaller > 0.72 * larger:
            continue
        # One room can open into another through a panel divider. Keep neighboring dialogue.
        area = cv2.dilate((src | eng).astype(np.uint8), edge) > 0
        en_near = cv2.dilate(eng.astype(np.uint8), ocr_fringe) > 0
        if ((area & (~valid[sl] | protected[sl])).any()
                or (src & ~en_near & en_text[sl] & (english[sl] < 160)).any()):
            continue
        lx, ly, lw, lh = cv2.boundingRect(ink.astype(np.uint8))
        moments = cv2.moments(inside.astype(np.uint8), binaryImage=True)
        dx = round(moments["m10"] / moments["m00"] - (lw - 1) / 2)
        dy = round(moments["m01"] / moments["m00"] - (lh - 1) / 2)
        if dx < 2 or dy < 2 or dx + lw + 2 > x1 - x0 or dy + lh + 2 > y1 - y0:
            continue
        placed = np.s_[dy - 2:dy + lh + 2, dx - 2:dx + lw + 2]
        if not inside[placed].all():
            continue
        letters = np.s_[ly - 2:ly + lh + 2, lx - 2:lx + lw + 2]
        paste = eng_inside[letters]
        # Keep the source outline and art. Move the whole English text block onto its white
        # paper, including punctuation outside OCR boxes ("I DON'T CARE." in Spy x Family).
        output = out[sl]
        output[area] = source[sl][area]
        output[inside] = 255
        output[placed][paste] = lettering[sl][letters][paste]
        mask[sl][area] = 0
        mask[sl][inside] = 255


def outlined_sfx_parts(tg, eg, lab, st, eligible, labels):
    """Find light glyph interiors edged with dark ink on mid-grey print (CLANG on KB 140)."""
    outlined = np.zeros(len(st), bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    for i in np.flatnonzero(eligible):
        x, y, w, h, _ = st[i]
        if not any(np.hypot(max(x - cx, cx - x - w, 0), max(y - cy, cy - y - h, 0)) < 6 * height
                   for _, cx, cy, height in labels):
            continue
        sl = np.s_[y:y + h, x:x + w]
        g = tg[sl]
        bright = ((g > 210) & (lab[sl] == i)).astype(np.uint8)
        _, glyphs, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
        contrast = np.bincount(glyphs[eg[sl] < g.astype(np.float32) - 34], minlength=len(stats))
        gw, gh, area = stats[:, 2], stats[:, 3], stats[:, 4]
        # Angled lettering can have a wide box even when the interior is a thin stroke.
        candidates = ((gh >= 32) & (gh <= 130) & (gw >= 8) & (gw < 0.85 * gh)
                      & (area < 0.55 * gw * gh) & (contrast > 0.2 * area))
        candidates[0] = False
        hits = []
        dark = g < 115
        for n in np.flatnonzero(candidates):
            glyph = (glyphs == n).astype(np.uint8)
            ring = (cv2.dilate(glyph, kernel) > 0) & (glyph == 0)
            if np.count_nonzero(ring & dark) > 0.3 * np.count_nonzero(ring):
                hits.append(n)
        outlined[i] = len(hits) >= 2 and contrast[hits].sum() > 250
    return outlined


def unread_sfx_exterior(lab, candidates, source_ink, english_ink, gray, text, dialogue, source_balloon, line_height):
    """Keep unread effects whose difference-mask component crosses a translated balloon rim."""
    exterior = np.zeros(lab.shape, bool)
    if not candidates.any():
        return exterior
    inside = lettered_balloon_interior(gray, dialogue, text, source_balloon, dialogue, rim=0)
    joined = candidates & (np.bincount(lab[inside], minlength=len(candidates)) > 0)
    if not joined.any():
        return exterior
    # Split at the dialogue balloon and measure the replacement ink beyond its rim (SSSSH...).
    margin = max(1, round(line_height / 2))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    outside = joined[lab] & (cv2.dilate(inside.astype(np.uint8), kernel) == 0)
    n, parts, bounds, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8))
    # Both editions need substantial, nearby ink of their own (the English label and its kana).
    near_source = cv2.dilate((source_ink & outside).astype(np.uint8), kernel) > 0
    source_count = np.bincount(parts[source_ink], minlength=n)
    english_count = np.bincount(parts[english_ink & near_source], minlength=n)
    area = bounds[:, cv2.CC_STAT_AREA]
    effect = (source_count > 300) & (source_count > 0.05 * area)
    effect &= (english_count > 300) & (english_count > 0.03 * area)
    effect[0] = False
    return effect[parts]


def soft_logo_boxes(th_gray, en, Wf, en_words, text):
    """Where the English edition prints its own soft chapter-title logo over the source's print.

    The Portuguese edition draws its chapter title logo as art (魔男のイチ on Ichi 107 p0) and the
    English edition replaced it with its own, lettered soft grey where the English page's text is
    solid black. Returns [(box, print)] in source px: the English logo's line box and the source's
    own heavy print round it, the printed logo with its romanization ("MADAN NO ICHI")."""
    if not en_words:
        return []
    H, W = th_gray.shape
    inv = cv2.invertAffineTransform(Wf)
    raw = cv2.cvtColor(en, cv2.COLOR_BGR2GRAY)
    tg = cv2.GaussianBlur(th_gray, (0, 0), 1.5)
    eg = cv2.GaussianBlur(cv2.warpAffine(raw, Wf, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderValue=255), (0, 0), 1.5)
    # (the source's own print that the English page erased)
    sonly = (tg < 100) & (eg > tg + 60)
    # (a logo is drawn at twice the page's dialogue lettering)
    lh = float(np.median([w["h"] for w in en_words])) or 1.0
    out = []
    for w in en_words:
        if w["h"] < 2.0 * lh:
            continue
        g = raw[int(w["y"]):int(w["y"] + w["h"]), int(w["x"]):int(w["x"] + w["w"])]
        ink = g[g < 200]
        # (a logo's ink is soft grey, never the solid black of lettering)
        if ink.size < 400 or np.count_nonzero(ink < 60) > 0.2 * ink.size:
            continue
        q = cv2.transform(np.float32([[[w["x"], w["y"]], [w["x"] + w["w"], w["y"]],
                                       [w["x"] + w["w"], w["y"] + w["h"]],
                                       [w["x"], w["y"] + w["h"]]]]), inv)[0].astype(np.int32)
        bm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(bm, [q], 1)
        sel = bm > 0
        # (the source's own heavy print under it, a tenth of the logo's own area)
        s = int(np.count_nonzero(sonly & sel))
        if s < 300 or s < 0.1 * np.count_nonzero(sel):
            continue
        # (and no source lettering read there: a soft title over the source's own text is that
        # text's translation, which still goes in)
        if np.count_nonzero(text & sel) > 0.15 * np.count_nonzero(sel):
            continue
        # (the printed logo round the English one: its romanization line sits just above the box)
        near = cv2.dilate(sel.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        printed = cv2.dilate((sonly & near).astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
        out.append((sel, printed))
    return out


def soft_logo_parts(mask, th, en, Wf, en_words, text):
    """Mask parts the English edition's soft title logo sits on: they stay as the source printed
    them, the Portuguese logo whole and the English grey logo not pasted over it (Ichi 107 p0).
    Returns a bool mask of those parts, or None when the page has no such logo."""
    boxes = [box for box, _ in soft_logo_boxes(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY), en, Wf,
                                               en_words, text)]
    if not boxes or not mask.any():
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8))
    hit = np.zeros(n, np.int64)
    for sel in boxes:
        hit += np.bincount(lab[sel], minlength=n)
    area = st[:, cv2.CC_STAT_AREA]
    # (a part the logo sits on: a tenth of the part under the logo's box)
    keep = hit > 0.1 * np.maximum(area, 1)
    keep[0] = False
    return (keep[lab] & (mask > 127)) if keep.any() else None


def _drawn_labels(words):
    """Tilted labels Lens splits across the drawing or reads with a piece of the kana."""
    tilted = [w for w in words if abs(np.sin(w.get("r", 0))) > .25]
    for w in tilted:
        tok = _label_tok(w["text"])
        if not tok or " " in tok:
            continue
        # Two fragmentary reads of a steep label ending in dots (#GH... / aH...).
        if len(tok) <= 2 and w["text"].endswith("...") and abs(np.sin(w["r"])) > .6:
            if any(o is not w and o["text"].endswith("...") and len(_label_tok(o["text"])) <= 2
                   and abs(o["r"] - w["r"]) < .3 and abs(o["x"] - w["x"]) < max(o["w"], w["w"])
                   and abs(o["y"] - w["y"]) < 1.5 * max(o["h"], w["h"]) for o in tilted):
                yield w
        # A small annotation printed repeatedly along a row of drawn effects
        # (OLD / GUYYY!!). Duplicate reads of one balloon do not count.
        if tok.isupper() and len(tok) >= 3 and tok not in _COMMON:
            peers = sorted(o["x"] for o in tilted if o["text"] == w["text"]
                           and abs(w["y"] - o["y"]) < 2 * w["h"] and abs(w["r"] - o["r"]) < .15)
            if any(min(x - peers[0], peers[-1] - x) > 3 * w["h"] for x in peers):
                yield w


def crossing_strokes(guide, displaced, caption, english_text, core):
    """Isolate donor strokes beside a repeated effect crossing a reflowed caption.

    Keep large connected line art, other words and non-white backgrounds.
    Removing the strokes before blending prevents the inpainter from
    smearing a severed kana across the space vacated by the caption.
    """
    seed = (displaced == 2) & caption
    if not seed.any():
        return None
    span = max(8, round(.03 * len(guide)))
    near = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 5) < span
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 155).astype(np.uint8))
    hit = np.bincount(labels[near & caption], minlength=n)
    prose = np.bincount(labels[english_text], minlength=n)
    take = ((hit > 15) & (prose == 0) & (stats[:, 2] < 1.5*span) & (stats[:, 3] < 1.5*span))
    take[0] = False
    strokes = cv2.dilate(take[labels].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    paper = cv2.blur((guide > 235).astype(np.float32), (span, span)) > .57
    return strokes & paper & ~english_text & ~core


def repeated_redraws(words, affine, source, guide, text):
    """Locate repeated donor labels beside redrawn ink the source OCR missed.

    Require independent local ink evidence at each occurrence. Ignore duplicate
    OCR tiles, preserve nearby sentences and never claim other panels by name.
    """
    groups = {}
    boxes = en_src_boxes([words], [affine])
    for word, (x, y, w, h, label) in zip(words, boxes):
        token = norm_text(label)
        if (not re.fullmatch(r"[A-Z]{3,8}[.!]*", label) or _likely_english_dialogue(label)
                or token.upper() in _COMMON or not 0 <= x < text.shape[1] or not 0 <= y < len(text)):
            continue
        rows = groups.setdefault(token, [])
        if not any(np.hypot(x-u,y-v) < max(h,b) for u,v,a,b in rows):
            rows.append((x,y,w,h))
    mask = np.zeros_like(text)
    erased = set()
    for token, rows in groups.items():
        if len(rows) < 3:
            continue
        for x,y,w,h in rows:
            # On a full-bleed drawing the editions can label opposite
            # sides of very large shared strokes. Only search farther if
            # there is no caption and the label repeats across the artwork.
            wide = len(rows) >= 4 and not text[max(0, int(y-3*h)):int(y+3*h),
                                               max(0, int(x-w)):int(x+w)].any()
            radius = round(max((3.5 if wide else 1.5)*w, 4*h))
            # A detached kana stroke can extend beyond the search area.
            # Use the wider window only after the inner region proves a redraw.
            reach = radius + round(2*h)
            x0, y0 = max(0, int(x)-reach), max(0, int(y)-reach)
            sl = np.s_[y0:int(y)+reach, x0:int(x)+reach]
            local = text[sl].copy()
            for u,v,a,b,label in boxes:
                if norm_text(label) in token or len(norm_text(label)) < 2 or (_kana_misread(label) and b > a):
                    continue
                if abs(x-u) < reach+a and abs(y-v) < reach+b:
                    cv2.rectangle(local.view(np.uint8), (int(u-.62*a-x0),int(v-.9*b-y0)),
                                  (int(u+.62*a-x0),int(v+.9*b-y0)), 1, -1)
            # A donor label printed on bare paper is never evidence of a redraw.
            # Look for thick strokes that exist only in the source edition.
            if wide and np.count_nonzero((source[sl] < 60) & (guide[sl] < 60)) < 5*w*h:
                radius = round(max(1.5*w, 4*h))
            ink = (source[sl] < 90) & (guide[sl] > 170) & ~local
            # A band of untouched paper or solid black under an English
            # annotation is not a redraw. Require local print, too.
            if wide:
                centre = source[max(0, int(y-h)):int(y+h), max(0, int(x-.6*w)):int(x+.6*w)]
                if centre.size and ((centre < 40).mean() > .98 or (centre > 225).mean() > .98):
                    radius = round(max(1.5*w, 4*h))
            ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
            yy, xx = np.ogrid[y0:y0+ink.shape[0], x0:x0+ink.shape[1]]
            ink[(abs(xx-x) > radius) | (abs(yy-y) > radius)] = 0
            if np.count_nonzero(ink) < max(220, .24*w*h):
                continue
            # Cover only the observed strokes, their outline, and the donor
            # label. Do not claim the entire search window around a repeat.
            distance = cv2.distanceTransform(1-ink, cv2.DIST_L2, 5)
            kana = (source[sl] > 190) & (guide[sl] < 75) & (distance < 3.6*h) & ~local
            kana = cv2.morphologyEx(kana.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            owned = (distance <= 1.5*h) | (cv2.distanceTransform(1-kana, cv2.DIST_L2, 5) <= .5*h)
            # A slanted donor label can extend beyond its unrotated box.
            extent = max(h, .55*w) if wide else h
            cv2.rectangle(owned.view(np.uint8), (int(x-.75*w-x0), int(y-extent-y0)),
                          (int(x+.75*w-x0), int(y+extent-y0)), 1, -1)
            mask[sl] |= owned & ~local
            for word,(u,v,a,b,label) in zip(words, boxes):
                if norm_text(label) in token and abs(u-x) < .55*w and abs(v-y) < .7*h:
                    erased.add(id(word))
    return mask, erased


def isolated_dark_labels(out, source, guide, words, affine, text, full):
    """Keep complete donor labels on solid black when the source has no ink.

    A mask boundary through white type can cut the outline in half. Only
    restore an isolated outlined label surrounded entirely by black source
    paper. Never replace adjacent line art or a source caption.
    """
    restored = set()
    for word, (x, y, w, h, label) in zip(words, en_src_boxes([words], [affine])):
        if not re.fullmatch(r"[A-Z]{3,8}", label) or _likely_english_dialogue(label):
            continue
        if w < 1.6*h or not 8 < h < .025*len(out):
            continue
        rect = ((x, y), (w + .8*h, 1.85*h), float(np.degrees(word.get("r", 0))))
        poly = cv2.boxPoints(rect).astype(np.int32)
        left, top, width, height = cv2.boundingRect(poly)
        if left < 0 or top < 0 or left+width > out.shape[1] or top+height > len(out):
            continue
        sl = np.s_[top:top+height, left:left+width]
        inside = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(inside, poly - np.array([left, top], np.int32), 1)
        use = inside > 0
        dark = cv2.cvtColor(source[sl], cv2.COLOR_BGR2GRAY) < 45
        if text[sl][use].any() or dark[use].mean() < .85:
            continue
        donor = cv2.cvtColor(guide[sl], cv2.COLOR_BGR2GRAY)
        if not .1 < (donor[use] > 170).mean() < .65:
            continue
        # A tilted label can graze the panel border. Reject connected
        # white shapes that run beyond the label, such as that border.
        n, components, stats, _ = cv2.connectedComponentsWithStats((donor > 90).astype(np.uint8))
        hit = np.bincount(components[use & dark], minlength=n)
        isolated = hit > .8 * stats[:, cv2.CC_STAT_AREA]
        isolated[0] = False
        if not isolated.any():
            continue
        strokes = cv2.dilate(isolated[components].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        use &= dark
        out[sl][use] = source[sl][use]
        out[sl][use & strokes] = guide[sl][use & strokes]
        full[sl][use] = 255
        restored.add(id(word))
    return restored


def label_fragments(words, labels):
    """Pair an OCR tile's clipped letter with an overlapping full label."""
    fragments = {}
    for part in words:
        token = norm_text(part["text"])
        if not 1 <= len(token) <= 2 or token in {"i", "a"}:
            continue
        x = part["x"] + part["w"]/2
        y = part["y"] + part["h"]/2
        for label in labels:
            full = norm_text(label["text"])
            if len(full) < 3 or not (full.startswith(token) or full.endswith(token)
                                     or _kana_misread(part["text"])):
                continue
            if part["w"] > .75*label["w"] or part["h"] > 1.6*label["h"]:
                continue
            rect = ((label["x"]+label["w"]/2, label["y"]+label["h"]/2),
                    (label["w"], label["h"]), float(np.degrees(label.get("r", 0))))
            if cv2.pointPolygonTest(cv2.boxPoints(rect), (float(x), float(y)), True) >= -.12*label["h"]:
                fragments[id(part)] = id(label)
                break
    return fragments


def unread_sfx(mask, th, en, Wf, en_words, text, source_balloon, erased=None):
    """The source's own sound effect that Lens did not read (a diagonal "CRRRR" over the English
    page's Japanese ギギ, OP 1197 p3): a lettering-mask component with no English line and no
    source line in it, where the source prints ink the English page lacks, stays as printed; so
    does the English page's lone label beside it ("HRRRGG"), which goes with it.
    Returns the reduced mask and the exterior of any translated balloon kept as source art."""
    H, W = mask.shape
    exterior = np.zeros(mask.shape, bool)
    m = (mask > 127).astype(np.uint8)
    if not m.any():
        return mask, exterior
    inv = cv2.invertAffineTransform(Wf)
    sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
    lines = np.zeros((H, W), np.uint8)
    lone = _en_lone(en_words) if en_words else []
    drawn = list(_drawn_labels(en_words or ()))
    lone.extend(drawn)
    # A turned label can be read twice, with and without its trailing dots (KSHUNK...).
    # Use the unpunctuated read's classification for the overlapping, taller box too.
    lone += [w for w in en_words or [] if w["text"].endswith("...") and abs(np.sin(w.get("r", 0))) > 0.5
             and any(_label_tok(w["text"]).upper() == _label_tok(o["text"]).upper()
                     and np.hypot(w["x"] + w["w"] / 2 - o["x"] - o["w"] / 2,
                                  w["y"] + w["h"] / 2 - o["y"] - o["h"] / 2) < w["h"] for o in lone)]
    labels = [(w, *(inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])), w["h"] * sc)
              for w in lone]
    fragments = label_fragments(en_words or (), lone)
    for w in en_words or []:
        if id(w) in fragments:
            continue
        q = cv2.transform(np.float32([[[w["x"], w["y"]], [w["x"] + w["w"], w["y"]], [w["x"] + w["w"], w["y"] + w["h"]],
                                       [w["x"], w["y"] + w["h"]]]]), inv)[0]
        if not any(w is l_ for l_ in lone):
            cv2.fillPoly(lines, [q.astype(np.int32)], 1)
    dialogue = lines > 0
    # (the source's lines count only as its dialogue: a line Lens read of the effect itself,
    # "AAAA", is what stays)
    lines |= (text > 0).astype(np.uint8)
    # the mask's parts away from every line (one mask part can run from a bubble across an effect)
    m &= (cv2.dilate(lines, np.ones((21, 21), np.uint8)) == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return mask, exterior
    tg = cv2.GaussianBlur(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    eg = cv2.GaussianBlur(cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), Wf, (W, H),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255), (0, 0), 1.5)
    sonly = ((tg < 100) & (eg > tg + 60)).astype(np.uint8)  # ink only the source prints
    # (or white letters on dark tone only the source prints: "TAK" on KB 139 p7)
    sonly |= ((tg > 170) & (eg < tg - 80) & (cv2.blur(tg, (41, 41)) < 110)).astype(np.uint8)
    hit_l = np.bincount(lab[lines > 0], minlength=n)
    hit_s = np.bincount(lab[sonly > 0], minlength=n)
    area = st[:, cv2.CC_STAT_AREA]
    # (big enough to be an effect: a few hundred px of the source's own ink, a twentieth of the part)
    mine = (hit_l == 0) & (hit_s > 300) & (hit_s > 0.05 * area)
    eligible = (hit_l == 0) & (hit_s > 300)
    eligible[0] = False
    outlined = outlined_sfx_parts(tg, eg, lab, st, eligible, labels)
    mine |= outlined
    # (not part of a bubble's text: a shout Lens read only in part, "AAAA" over "AH!!!", is the
    # bubble's dialogue, which goes English with the rest of it)
    # (the bubble: a closed paper area, not reaching the page edge, that holds source dialogue)
    g0 = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
    pn, plab, pst, _ = cv2.connectedComponentsWithStats((g0 > 200).astype(np.uint8), connectivity=4)
    closed = (pst[:, 0] > 0) & (pst[:, 1] > 0) & (pst[:, 0] + pst[:, 2] < W) & (pst[:, 1] + pst[:, 3] < H)
    talky = np.bincount(plab[cv2.dilate((text > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0], minlength=pn) > 0
    bub = closed & talky
    bub[0] = False
    # (nor a part an English line of words sits in or right by: a title block, the English credit
    # over the source's logo, is the English page's lettering there)
    # (told by the English line's box lying over the source's own non-dialogue ink, its logo)
    eln = en_line_mask([w for w in en_words or () if w not in drawn], Wf, (H, W)).astype(np.uint8)
    if eln.any():
        ln_n, ln_lab, ln_st, _ = cv2.connectedComponentsWithStats(eln)
        over = np.bincount(ln_lab[(sonly > 0) & (text == 0)], minlength=ln_n) > 0.15 * ln_st[:, cv2.CC_STAT_AREA]
        over[0] = False
        if over.any():
            bad = cv2.dilate(over[ln_lab].astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            mine &= np.bincount(lab[bad], minlength=n) == 0
    for i in np.nonzero(mine)[0]:
        ring = cv2.dilate((lab == i).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ids, cnt = np.unique(plab[ring & (g0 > 200)], return_counts=True)
        if len(ids) and bub[ids[cnt.argmax()]] and ids[cnt.argmax()] > 0:
            mine[i] = False
    mine[0] = False
    if en_words and text.any() and (eligible & ~mine).any():
        source_ink = (tg < 100) & (eg > tg + 60)
        english_ink = (eg < 100) & (tg > eg + 60)
        candidates = eligible & ~mine & (np.bincount(lab[english_ink], minlength=n) > 300)
        line_height = np.median([min(w["w"], w["h"]) for w in en_words]) * sc
        exterior = unread_sfx_exterior(lab, candidates, source_ink, english_ink, g0, text, dialogue,
                                       source_balloon, line_height)
    # (nor a part under the English page's own soft title logo: the Portuguese edition's title
    # logo stays as printed, and the English grey logo is not pasted over it, Ichi 107 p0)
    logo = soft_logo_parts(mask, th, en, Wf, en_words, text)
    if not mine.any() and logo is None:
        return mask, exterior
    out = mask.copy()
    if logo is not None:
        out[logo] = 0
    drop = mine[lab]
    out[drop] = 0
    # the rest of the mask over the effect's own strokes (a part near a line, "AAAA"'s feet)
    om = mask > 127
    on_, olab = cv2.connectedComponents(om.astype(np.uint8))
    ids = np.unique(olab[drop])
    hit_ = np.isin(olab, ids[ids > 0])
    strokes = cv2.dilate(sonly, np.ones((7, 7), np.uint8)) > 0
    # (right round the effect only: the same mask part can run into a bubble's English text)
    close = cv2.dilate(drop.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    out[hit_ & strokes & close & (text == 0)] = 0
    # the English label beside it, its whole box
    distance = cv2.distanceTransform((~drop).astype(np.uint8), cv2.DIST_L2, 5)
    # The editions can label opposite ends of the same drawn effect (KLANG above CLANG).
    # Reach farther from outlined glyphs only to an isolated part with no source ink.
    far = cv2.distanceTransform((~(mine & outlined)[lab]).astype(np.uint8), cv2.DIST_L2, 5) \
        if (mine & outlined).any() else None
    for w, x, y, height in labels:
        cx, cy = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        part = lab[cy, cx]
        detached = (far is not None and far[cy, cx] < 6 * height and part > 0
                    and hit_s[part] == 0 and max(st[part, 2:4]) < 6 * height)
        if detached:
            out[lab == part] = 0
        if distance[cy, cx] <= 60 or detached:
            if erased is not None:
                erased.add(id(w))
                erased.update(part for part, parent in fragments.items() if parent == id(w))
            g = 0.5 * height
            box = cv2.boxPoints(((float(x), float(y)), (w["w"] * sc + 2 * g, height + 2 * g),
                                 float(np.degrees(w.get("r", 0))))).astype(np.int32)
            lb = np.zeros((H, W), np.uint8)
            cv2.fillPoly(lb, [box], 1)
            owned = (lb > 0) & (text == 0) & ~dialogue
            exterior |= owned
            out[owned] = 0
    if os.environ.get("MT_DBG"):
        print("unread sfx:", int(mine.sum()), "part(s) kept as printed", flush=True)
        if logo is not None:
            print("soft title logo:", int(np.count_nonzero(logo)), "px kept as printed", flush=True)
    return out, exterior


def unlettered_effect(mask, th, en, Wf, en_words, text):
    """The English page's untranslated Japanese effect that the source redrew as plain art (グッ over
    the speed lines above "TING!!", OP 1197 p3): a lettering-mask part with no English word and no
    source line in it, where the English page alone prints heavy brush strokes, is no lettering;
    the source stays there."""
    H, W = mask.shape
    m = (mask > 127).astype(np.uint8)
    if not m.any() or not en_words:
        return mask
    inv = cv2.invertAffineTransform(Wf)
    sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
    lines = np.zeros((H, W), np.uint8)
    for w in en_words:
        q = cv2.transform(np.float32([[[w["x"], w["y"]], [w["x"] + w["w"], w["y"]], [w["x"] + w["w"], w["y"] + w["h"]],
                                       [w["x"], w["y"] + w["h"]]]]), inv)[0]
        cv2.fillPoly(lines, [q.astype(np.int32)], 1)
    lines |= (text > 0).astype(np.uint8)
    m &= (cv2.dilate(lines, np.ones((21, 21), np.uint8)) == 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return mask
    tg = cv2.GaussianBlur(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    eg = cv2.GaussianBlur(cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), Wf, (W, H),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255), (0, 0), 1.5)
    eonly = (eg < 100) & (tg > eg + 60)  # ink only the English page prints
    # (heavy: a brush stroke several times as thick as the English page's dialogue lettering,
    # whose letters are about a seventh of their line's height)
    half = cv2.distanceTransform((eg < 100).astype(np.uint8), cv2.DIST_L2, 5)
    heavy = np.zeros(n, np.float32)
    np.maximum.at(heavy, lab[eonly], half[eonly])
    hit_e = np.bincount(lab[eonly], minlength=n)
    lh = float(np.median([w["h"] for w in en_words])) * sc
    area = st[:, cv2.CC_STAT_AREA]
    # (not a solid block, whose strokes run wider than half a line: the English page's "To be
    # continued!" banner, white letters cut out of black)
    # (nor ink over the source's own heavy print that the English page lacks: the source's title
    # logo, which the English page replaced with its own, "KAGURABACHI" over カグラバチ)
    sonly = (tg < 100) & (eg > tg + 60)
    hit_s = np.bincount(lab[sonly], minlength=n)
    alien = (hit_e > 300) & (hit_e > 0.2 * area) & (heavy > 0.2 * lh) & (heavy < 0.5 * lh) & (hit_s < 0.25 * hit_e)
    alien[0] = False
    if os.environ.get("MT_DBG"):
        for i in np.nonzero((hit_e > 300))[0]:
            if i:
                print("en-only part", st[i][:4].tolist(), "ink", int(hit_e[i]), "src", int(hit_s[i]), "area", int(area[i]),
                      "half %.1f lh %.1f" % (heavy[i], lh), "drop", bool(alien[i]), flush=True)
    if not alien.any():
        return mask
    out = mask.copy()
    out[alien[lab]] = 0
    return out


def en_line_mask(en_words, Wf, shape):
    """The English page's lines of words (not its lone labels) in source px, a little grown."""
    H, W = shape
    m = np.zeros((H, W), np.uint8)
    if not en_words:
        return m > 0
    inv = cv2.invertAffineTransform(Wf)
    sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
    lone = {id(w) for w in _en_lone(en_words)}
    for w in en_words:
        tok = _label_tok(w["text"])
        # (several words: a stacked label, "DOOM A", is one word and a misread)
        if id(w) in lone or len([t for t in tok.split() if len(t) >= 2]) < 2:
            continue
        c = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
        g = 0.25 * w["h"] * sc
        cv2.fillPoly(m, [cv2.boxPoints(((float(c[0]), float(c[1])), (w["w"] * sc + 2 * g, w["h"] * sc + 2 * g),
                                           float(np.degrees(w.get("r", 0))))).astype(np.int32)], 1)
    return m > 0


def sfx_english_line_mask(en_words, Wf, keep):
    """Grown English OCR boxes whose centres fall outside the kept effect."""
    H, W = keep.shape
    mask = np.zeros((H, W), np.uint8)
    if not en_words:
        return mask > 0
    inv = cv2.invertAffineTransform(Wf)
    sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
    for w in en_words:
        cx, cy = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
        if 0 <= cx < W and 0 <= cy < H and not keep[int(cy), int(cx)]:
            g = 0.25 * w["h"] * sc
            rect = ((float(cx), float(cy)), (w["w"] * sc + 2 * g, w["h"] * sc + 2 * g),
                    float(np.degrees(w.get("r", 0))))
            cv2.fillPoly(mask, [cv2.boxPoints(rect).astype(np.int32)], 1)
    return mask > 0


def wide_en_lines(en_words, Wf, width):
    """English reads wide enough to be a title or a credit line, never a sound-effect label."""
    sc = float(np.sqrt(abs(np.linalg.det(Wf[:, :2]))))
    return [w for w in en_words or [] if w["w"] >= max(0.4 * width * sc, 10 * w["h"])
            and len(_label_tok(w["text"]).split()) >= 3]


def display_line_letters(clipped, en_words, Wf, shape):
    """Letters of a wide translated line (a credit, a title) that a kept effect cut: the line's
    own band goes back whole across the effect, its letters on top of it where they cross."""
    H, W = shape
    over = np.zeros((H, W), bool)
    for center, (bw, bh), angle in word_boxes_small(wide_en_lines(en_words, Wf, W), Wf):
        pad = 0.25 * min(bw, bh)
        box = cv2.boxPoints((center, (bw + 2 * pad, bh + 2 * pad), angle)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(box)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x0 >= x1 or y0 >= y1 or not clipped[y0:y1, x0:x1].any():
            continue
        line = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(line, [box], 1, offset=(-x0, -y0))
        over[y0:y1, x0:x1] |= line > 0
    return over


def display_line_paper(gray, clipped, core, text, en_words, Wf):
    """Paper under a wide translated line clipped by the margin of nearby kept lettering."""
    H, W = gray.shape
    restored = np.zeros_like(clipped)
    lines = wide_en_lines(en_words, Wf, W)
    for center, (bw, bh), angle in word_boxes_small(lines, Wf):
        pad = 0.25 * min(bw, bh)
        box = cv2.boxPoints((center, (bw + 2 * pad, bh + 2 * pad), angle)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(box)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x0 >= x1 or y0 >= y1:
            continue
        sl = np.s_[y0:y1, x0:x1]
        if not clipped[sl].any():
            continue
        line = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(line, [box], 1, offset=(-x0, -y0))
        if (line & core[sl]).any() or (line & text[sl]).sum() < 0.35 * line.sum():
            continue
        paper = cv2.erode((gray[sl] > 240).astype(np.uint8), np.ones((5, 5), np.uint8))
        # The kept margin also fades across the rest of the glyph (the ends of the chapter
        # title under ONE PIECE). Cover the fade while staying off the source's printed ink.
        fringe = cv2.dilate(line & clipped[sl], np.ones((17, 17), np.uint8))
        restored[sl] |= (line & paper & fringe) > 0
    return restored


def matched_en_lines(mask, keep, src_words, en_words, Wf):
    """English lines that letter the same words as a source line kept as printed ("COLLIER",
    a credit "By Takeru Hokazono" beside "DE TAKERU HOKAZONO"): out of the lettering mask, or
    both editions' versions print. Returns (mask, erased area)."""
    H, W = mask.shape
    gone = np.zeros((H, W), bool)
    if not en_words or not src_words or not keep.any():
        return mask, gone
    wds = lambda t: [w for w in re.split(r"[^A-Z]+", t.upper()) if w]
    kept = [b for b in src_words if keep[min(int(b["y"] + b["h"] / 2), H - 1), min(int(b["x"] + b["w"] / 2), W - 1)]]
    if not kept:
        return mask, gone
    inv = cv2.invertAffineTransform(Wf)
    sc = float(np.sqrt(abs(np.linalg.det(inv[:, :2]))))
    out = mask.copy()
    for w in en_words:
        e = wds(w["text"])
        if not e:
            continue
        c = inv @ np.array([w["x"] + w["w"] / 2, w["y"] + w["h"] / 2, 1.0])
        for b in kept:
            t = wds(b["text"])
            # (the same words both ways: "LUFFY?!" kept is not "LUFFY?!! THAT'S")
            fw = lambda xs, ys: all(len(a) <= 2 or any(a == y or _same_word(a, y) for y in ys) for a in xs)
            if not t or not any(len(a) >= 3 for a in t) or not fw(t, e) or not fw(e, t):
                continue
            # (the source's display lettering, drawn bigger than the English line: a same-size
            # pair, "DORO-RON" in both, is an effect the label rules handle)
            if min(b["w"], b["h"]) < 1.3 * min(w["w"], w["h"]) * sc and not _only_name(b["text"]):
                continue
            if np.hypot(c[0] - b["x"] - b["w"] / 2, c[1] - b["y"] - b["h"] / 2) > 4 * max(b["h"], w["h"] * sc, 20):
                continue
            g = 0.4 * w["h"] * sc
            lb = np.zeros((H, W), np.uint8)
            cv2.fillPoly(lb, [cv2.boxPoints(((float(c[0]), float(c[1])), (w["w"] * sc + 2 * g, w["h"] * sc + 2 * g),
                                                float(np.degrees(w.get("r", 0))))).astype(np.int32)], 1)
            out[lb > 0] = 0
            gone |= lb > 0
            break
    return out, gone


def display_line_ink(gray, lines, x0, y0):
    """Find whole glyphs in tight OCR line boxes, including their punctuation."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 128).astype(np.uint8), connectivity=8)
    x, y, w, h, area = stats.T
    glyph = np.zeros(len(stats), bool)
    band = np.zeros(gray.shape, np.uint8)
    for left, top, right, bottom, height in lines:
        margin = 0.15 * height
        l, t = left - x0 - margin, top - y0 - margin
        r, b = right - x0 + margin, bottom - y0 + margin
        within = (x >= l) & (x + w <= r) & (y >= t) & (y + h <= b)
        within &= (area >= 0.008 * height ** 2) & (w < 2.65 * height) & (h < 1.25 * height)
        tall = within & (h > 0.47 * height) & (area > 0.055 * height ** 2)
        if tall.sum() < 5:
            continue
        # Isolated punctuation stays with its line. Thin fragments outside the line's
        # actual baseline are often edges of the drawing showing through a white halo.
        first, last = np.median(y[tall]), np.median((y + h)[tall])
        glyph |= tall | (within & (y < last + 0.08 * height) & (y + h > first - 0.12 * height))
        cv2.rectangle(band, (round(l), round(t)), (round(r), round(b)), 1, -1)
    glyph[0] = False
    return glyph[labels], band > 0, labels, stats


def rebuild_display_lines(out, th, en_c, mask, src_rects, en_rects, scale, donors, protect=None):
    """Preserve source art around wide display lines, using a sharp aligned edition as evidence.
    `protect`: pixels another stage has already rebuilt and this one must leave alone."""
    if not donors or not src_rects or not en_rects:
        return

    def bounds(rects, min_aspect=0):
        lines = []
        for rect in rects:
            w, h = sorted(rect[1], reverse=True)
            if w < min_aspect * h:
                continue
            pos = cv2.boxPoints(rect) / scale
            lines.append((*pos.min(axis=0), *pos.max(axis=0), h / scale))
        return lines

    H, W = mask.shape
    src = [line for line in bounds(src_rects, 6) if line[2] - line[0] >= max(0.4 * W, 10 * line[4])]
    eng = bounds(en_rects, 6)
    all_english = bounds(en_rects)
    if not src or not eng:
        return
    wide = np.zeros((H, W), np.uint8)
    for l, t, r, b, h in src:
        cv2.rectangle(wide, (round(l - h), round(t - h)), (round(r + h), round(b + h)), 1, -1)
    _, labels, regions, _ = cv2.connectedComponentsWithStats(wide)
    grow = lambda m, r: cv2.dilate(m.astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    blur = lambda im: cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.6)
    for group, (x, y, w, h, _) in enumerate(regions[1:], 1):
        def overlaps(line):
            l, t, r, b, _ = line
            cx, cy = int(np.clip((l + r) / 2, 0, W - 1)), int(np.clip((t + b) / 2, 0, H - 1))
            return labels[cy, cx] == group

        source_lines = [line for line in src if overlaps(line)]
        english_lines = [line for line in eng if overlaps(line)]
        if not source_lines or not english_lines:
            continue
        pad = int(max(line[4] for line in source_lines))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        sl = np.s_[y0:min(H, y + h + pad), x0:min(W, x + w + pad)]
        active = mask[sl] > 0
        sg = cv2.cvtColor(th[sl], cv2.COLOR_BGR2GRAY)
        eg = cv2.cvtColor(en_c[sl], cv2.COLOR_BGR2GRAY)
        source_ink, source_band, _, _ = display_line_ink(sg, source_lines, x0, y0)
        english_ink, english_band, components, stats = display_line_ink(eg, english_lines, x0, y0)
        if source_ink.sum() < 100 or english_ink.sum() < 100:
            continue
        sb, eb = blur(sg), blur(eg)
        # Use unchanged print to identify the same master and align its linework locally.
        clean = ~active & ~source_band & ~english_band
        refs = []
        for donor, valid in donors:
            dg = donor[sl]
            sample = clean & valid[sl]
            sharp, corr = donor_quality(dg, sg, sample)
            if sharp >= 0.72 and corr >= 0.70:
                refs.append((corr, dg, sample, valid[sl]))
        if not refs:
            continue
        _, dg, sample, valid = max(refs, key=lambda item: item[0])
        db = blur(dg)
        try:
            criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-6)
            _, transform = native.align(sb, db, np.eye(2, 3, dtype=np.float32),
                                                cv2.MOTION_TRANSLATION, criteria,
                                                sample.astype(np.uint8), 3)
            if np.max(np.abs(transform[:, 2])) < 1:
                dg = cv2.warpAffine(dg, transform, sg.shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
                db = blur(dg)
        except cv2.error:
            pass

        # OCR lines outside the group can still cross its write mask. Also protect
        # isolated English ink on light print, including marks OCR did not box.
        other_text = np.zeros(sg.shape, np.uint8)
        for l, t, r, b, height in all_english:
            if (l, t, r, b, height) in english_lines:
                continue
            margin = max(2, 0.15 * height)
            cv2.rectangle(other_text, (round(l - x0 - margin), round(t - y0 - margin)),
                          (round(r - x0 + margin), round(b - y0 + margin)), 1, -1)
        on_paper = (sb > 235) & (db > 235)
        paper_ink = grow(english_only_ink(sg, eg) & english_only_ink(dg, eg) & on_paper, 2)
        eligible = active & valid & (other_text == 0)
        source_print = sb < 245
        print_pad = 2 * SY_GROW + SY_RING

        # A display title on paper can run right up against a printed panel. Preserve
        # confirmed source art there, and keep the margin paper when the title is removed.
        english_rim = grow(english_ink, SY_RING + 1)
        english_paper = english_band & ~english_rim
        paper_share = np.count_nonzero(english_paper & (eg > 240)) / max(english_paper.sum(), 1)
        if os.environ.get("MT_LOCKDBG"):
            print(f"display: {x},{y} paper={paper_share:.3f} source ink={source_ink.sum()}", flush=True)
        if paper_share > 0.93:
            near_line = grow(source_band | english_band, max(2 * SY_GROW, pad // 2))
            area = eligible & near_line & ~paper_ink
            if protect is not None:
                area &= ~protect[sl]
            agree = np.abs(sb - db) < 22
            printed = grow(source_print & (db < 245) & agree, print_pad)
            common = area & printed & ~english_rim & ~grow(source_ink, 2) & agree
            # A mark left by source lettering can extend beyond its OCR glyphs.
            # Require darker source ink nearby before clearing its residual pixels.
            old_marks = (sb + 20 < db) & grow(source_band, SY_RING)
            composite_gray = cv2.cvtColor(out[sl], cv2.COLOR_BGR2GRAY)
            residual = grow(old_marks & (composite_gray < 235), SY_GROW)
            paper = area & (printed | residual) & ~grow(english_ink, 2)
            paper &= (eg > 246) & (dg > 245) & grow(composite_gray < 245, 2)
            out[sl][common] = th[sl][common]
            out[sl][paper] = 255
            if os.environ.get("MT_LOCKDBG"):
                print(f"display paper: common {common.sum()} paper {paper.sum()}", flush=True)
            continue

        # The alternate edition must expose the print under the old caption.
        # A translated caption of its own has a run of glyphs in the same band.
        donor_ink, _, _, _ = display_line_ink(dg, source_lines + english_lines, x0, y0)
        if os.environ.get("MT_LOCKDBG"):
            print(f"display: donor ink={donor_ink.sum()} outline over ink={(english_rim & (eg > 235) & (db < 80)).sum()}",
                  flush=True)
        if donor_ink.sum() > 0.08 * source_ink.sum():
            continue
        if (english_rim & (eg > 235) & (db < 80)).sum() < 200:
            continue
        # Remove even small art strokes from the glyphs when the same stroke and
        # its immediate surround are already present on the unlettered print.
        nearby = cv2.boxFilter((np.abs(db - eb) < 22).astype(np.float32), -1, (7, 7)) > 0.85
        common = np.bincount(components[english_ink & nearby], minlength=len(stats))
        english_ink &= common[components] < 0.8 * stats[components, cv2.CC_STAT_AREA]
        # Fill letter counters with the same white as the outer outline.
        silhouette = english_ink.astype(np.uint8)
        contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(silhouette, contours, -1, 1, cv2.FILLED)
        distance = cv2.distanceTransform(1 - silhouette, cv2.DIST_L2, 5)
        outline = np.clip(SY_RING + 0.5 - distance, 0, 1)
        changed = (np.abs(sb - db) > 20) & grow(source_band, SY_RING)
        damaged = grow(changed, 3) & grow(source_band, SY_RING + 2)
        # The sampling margin can reach the next block of text below the caption.
        end = int(max(line[3] for line in source_lines + english_lines)) - y0 + 2 * SY_RING
        region = eligible & (grow(source_print, print_pad) | damaged)
        if protect is not None:
            region &= ~protect[sl]
        region &= np.arange(sg.shape[0])[:, None] < end
        # Keep the artwork writes outside the glyphs and composite their English
        # ink separately with the same edge treatment as the redrawn outline.
        edge = region & grow(english_ink, 1)
        restore = region & ~edge & ~paper_ink
        window = out[sl]
        window[restore] = th[sl][restore]
        window[restore & damaged] = dg[restore & damaged, None]
        if SY_LOCK:
            clean_caption_stubs(window, dg, restore, outline >= 0.5, valid)
        white = restore & (outline > 0)
        weight = outline[white, None]
        window[white] = np.rint(window[white] * (1 - weight) + 255 * weight).astype(np.uint8)
        window[edge] = np.minimum(255, eg[edge].astype(np.float32) * (255.0 / 225)).astype(np.uint8)[:, None]
        if os.environ.get("MT_LOCKDBG"):
            print(f"display outline: donor {int((restore & damaged).sum())}", flush=True)


def clean_caption_stubs(out, donor, area, outline, valid):
    """Continue a dot screen over short line fragments exposed between an outline and solid ink."""
    kernel = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    dg = donor.astype(np.float32)
    ink = cv2.GaussianBlur(dg, (0, 0), 0.85) < 115
    bulk = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, kernel(4)) > 0
    strand = ink & ~bulk & ~outline & area
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strand.astype(np.uint8), connectivity=8)
    rim = cv2.dilate(outline.astype(np.uint8), kernel(2)) > 0
    solid = cv2.dilate(bulk.astype(np.uint8), kernel(2)) > 0
    on_rim = np.bincount(labels[strand & rim], minlength=len(stats)) > 0
    on_solid = np.bincount(labels[strand & solid], minlength=len(stats)) > 0
    _, _, w, h, count = stats.T
    stub = on_rim & on_solid & (w >= 2 * h) & (w <= 18) & (h <= 6) & (count >= 8)
    if not stub.any():
        return
    replace = (cv2.dilate(stub[labels].astype(np.uint8), kernel(2)) > 0) & ~bulk & ~outline & area
    target = cv2.dilate(replace.astype(np.uint8), kernel(4)) > 0
    screen, used = phase_screens(dg, dg, target, ink | ~valid, blank=True)
    replace &= used
    out[replace] = screen[replace, None]


def restore_straight_rules(out, source, english, mask):
    """Keep shared printed rules where lettering replacement has lightened the stroke."""
    sg = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    og = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    damaged = (sg < 110) & (og > 145) & (mask > 0)
    if not damaged.any():
        return

    for vertical in (False, True):
        src, eng, result, lost, active = (sg, english, og, damaged, mask)
        if vertical:
            src, eng, result, lost, active = (src.T, eng.T, result.T, lost.T, active.T)

        def runs(gray):
            ink = (gray < 110).astype(np.uint8)
            ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
            return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 121), np.uint8))

        # Both editions must print a long, thin stroke at the same place (OP 1198 p12).
        rule = runs(src) & cv2.dilate(runs(eng), np.ones((5, 1), np.uint8))
        thick = cv2.morphologyEx(rule, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
        rule &= 1 - thick
        gap = lost & (rule > 0)
        pale = cv2.erode(result, np.ones((5, 1), np.uint8)) > 195
        missing = cv2.morphologyEx((gap & pale).astype(np.uint8), cv2.MORPH_OPEN,
                                   np.ones((1, 15), np.uint8)) > 0
        if not missing.any():
            continue
        # Recover the whole faded stretch around a break, including its short surviving pieces.
        faded = cv2.morphologyEx(gap.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8))
        _, sections = cv2.connectedComponents(faded)
        span = np.isin(sections, np.unique(sections[missing])).astype(np.uint8)
        span = cv2.dilate(span, np.ones((1, 21), np.uint8))
        border = cv2.dilate(span, np.ones((7, 1), np.uint8)) > 0
        border &= (cv2.dilate(rule, np.ones((5, 1), np.uint8)) > 0)
        border &= (eng < 245) | (src > 240)

        # Clear grey traces left on the English gutter paper next to the broken rule (OP 1199 p5).
        paper = (cv2.dilate(span, np.ones((27, 1), np.uint8)) > 0)
        paper &= (cv2.erode((eng > 245).astype(np.uint8), np.ones((1, 11), np.uint8)) > 0)
        paper &= (active > 0) & (result > 60) & (result < 245) & ~border
        if vertical:
            border, paper = border.T, paper.T
        out[border] = source[border]
        out[paper] = english[paper, None]


def restore_punctuation(out, source, english, mask, original, valid, protected, en_rects, scale):
    """Paste isolated English punctuation and its paper (the dots beneath WELL)."""
    src = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    eng = cv2.cvtColor(english, cv2.COLOR_BGR2GRAY)
    ink = (eng < 128).astype(np.uint8)
    join = (2 * round(2.5 / scale) + 1, 2 * round(1.6 / scale) + 1)
    groups = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, join))
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(groups)
    _, marks, parts, centers = cv2.connectedComponentsWithStats(ink)
    H, W = src.shape
    search = round(5.5 / scale)
    margin = max(1, round(1.5 / scale))
    lines = []
    for rect in en_rects:
        corners = cv2.boxPoints(rect) / scale
        center = corners.mean(axis=0)
        cx, cy = np.rint(center).astype(int)
        if 0 <= cx < W and 0 <= cy < H and mask[cy, cx] > 127:
            lines.append((*center, *np.ptp(corners, axis=0)))

    def aligned_dots(stats, xy):
        if len(stats) != 3:
            return False
        w, h = stats[:, 2:4].T * scale
        gaps = np.diff(np.sort(xy[:, 0]))
        return (np.all((1.25 <= w) & (w <= 5) & (1.25 <= h) & (h <= 5))
                and np.ptp(xy[:, 1]) <= 0.6 * max(stats[:, 3])
                and gaps.min() >= 0.7 * max(stats[:, 2]) and gaps.max() <= 1.4 * gaps.min())

    for group, (x, y, w, h, _) in enumerate(boxes[1:], 1):
        width, height = (w - join[0] + 1) * scale, (h - join[1] + 1) * scale
        if not (7 <= width <= 23 and 2 <= height <= 20):
            continue
        sl = np.s_[y:y + h, x:x + w]
        ids = np.unique(marks[sl][(labels[sl] == group) & (marks[sl] > 0)])
        if len(ids) not in (3, 4):
            continue
        stats, xy = parts[ids], centers[ids]
        left, top = stats[:, :2].min(axis=0)
        right, bottom = (stats[:, :2] + stats[:, 2:4]).max(axis=0)
        dots = aligned_dots(stats, xy)
        if dots:
            # The source also prints the mark, possibly a few pixels off the English baseline.
            if not (original[top:bottom, left:right] > 127).any():
                continue
            x0, y0 = max(0, left - search), max(0, top - search)
            sample = src[y0:bottom + search, x0:right + search]
            _, _, source_stats, source_xy = cv2.connectedComponentsWithStats((sample < 128).astype(np.uint8))
            # The search margin can graze the previous line. Count only complete
            # components. The smaller paste margin must still be clear paper.
            sx, sy, sw, sh, _ = source_stats.T
            complete = (sx > 0) & (sy > 0) & (sx + sw < sample.shape[1]) & (sy + sh < sample.shape[0])
            complete[0] = False
            source_stats = source_stats[complete]
            if not aligned_dots(source_stats, source_xy[complete]):
                continue
            left = min(left, x0 + source_stats[:, 0].min())
            top = min(top, y0 + source_stats[:, 1].min())
            right = max(right, x0 + (source_stats[:, 0] + source_stats[:, 2]).max())
            bottom = max(bottom, y0 + (source_stats[:, 1] + source_stats[:, 3]).max())
        elif len(ids) == 4:
            # A pair of exclamation points can be the next line of a caption Lens did read.
            upper, lower = np.argsort(xy[:, 1]).reshape(2, 2)
            widths, heights = stats[:, 2:4].T * scale
            near = any(abs((left + right) / 2 - cx) < 0.25 * lw
                       and 0 < top - cy - lh / 2 < 0.8 * lh for cx, cy, lw, lh in lines)
            if (not near or not np.all((5 <= heights[upper]) & (heights[upper] <= 13))
                    or not np.all(widths[upper] < heights[upper])
                    or not np.all((1.25 <= heights[lower]) & (heights[lower] <= 5))
                    or np.ptp(xy[upper, 1]) * scale > 2.5 or np.ptp(xy[lower, 1]) * scale > 2.5
                    or np.max(np.abs(np.sort(xy[upper, 0]) - np.sort(xy[lower, 0]))) * scale > 5):
                continue
            if (src[top:bottom, left:right] < 225).any():
                continue
        else:
            continue
        if left < margin or top < margin or right + margin > W or bottom + margin > H:
            continue
        patch = np.s_[top - margin:bottom + margin, left - margin:right + margin]
        if not valid[patch].all() or (protected is not None and protected[patch].any()):
            continue
        paper = (src[patch] >= 225) & (eng[patch] >= 225)
        rim = np.ones_like(paper)
        rim[margin:-margin, margin:-margin] = False
        if dots:
            # Both boxes end at the 128 threshold. Their first exterior pixel
            # can still be antialiased, especially on a three-pixel dot.
            fringe = cv2.dilate(((src[patch] < 128) | (eng[patch] < 128)).astype(np.uint8),
                                np.ones((3, 3), np.uint8)) > 0
            paper |= fringe & (src[patch] >= 128) & (eng[patch] >= 128)
        if paper[rim].mean() < 0.94:
            continue
        error = np.abs(out[patch][..., 0].astype(np.int16) - english[patch][..., 0])
        # The full mark and the paper between its pieces take the same paste weight.
        if np.count_nonzero(error > 48) >= 3:
            out[patch] = english[patch]
            mask[patch] = 255


def clear_caption_ellipsis(out, gray, english, valid, lines, caption, core):
    """Remove three stranded source dots where a caption reflowed beside a kept sound."""
    if caption is None:
        return
    for line in lines or ():
        if (not line["text"].rstrip().endswith(("...", "…")) or len(norm_text(line["text"])) < 4
                or abs(line.get("r", 0)) > .06):
            continue
        x, y, w, h = (round(line[k]) for k in ("x", "y", "w", "h"))
        if h < 12 or w < 3*h or not core[max(0,y-h):y+2*h, max(0,x+w-2*h):x+w+h].any():
            continue
        sl = np.s_[max(0,y):y+h+4, max(0,x+w-2*h):x+w+5]
        ink = gray[sl] < 150
        if not ink.any():
            continue
        _, labels, stats, xy = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        a, b, width, height, _ = stats.T
        ids = np.flatnonzero((width >= .12*h) & (width < .35*h) & (height >= .12*h)
                             & (height < .35*h) & (b > .5*h) & (a > 0))
        if len(ids) != 3 or np.ptp(xy[ids, 1]) > .12*h:
            continue
        gaps = np.diff(np.sort(xy[ids, 0]))
        if gaps.min() < .25*h or gaps.max() > min(.7*h, 1.35*gaps.min()):
            continue
        dots = np.isin(labels, ids)
        rim = cv2.dilate(dots.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if (not caption[sl][dots].all() or core[sl][dots].any() or not valid[sl][rim].all()
                or (gray[sl][rim & ~dots] < 150).any() or (english[sl][rim] < 225).any()):
            continue
        rim &= ~core[sl]
        out[sl][rim] = english[sl][rim]


def transplant_page(th, en_items, debug=None, local=True, stray=True, page=None, words=None,
                    sr_everywhere=False, tone=True, curve=True, src_words=None, exclude=None, rebuild=True,
                    donors=None, sfx_masks=None, proof=None, keep_sfx=None, suppressed=None, notice_sources=(), master_pass=None):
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
    sfx_k = sfx_t = None
    if keep_sfx is None:
        keep_sfx = keep_source_sfx()
    if keep_sfx:
        affines = [it[2] for it in en_items]
        th_gray = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
        sfx_en = np.min([cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), Wf, (Wd, H),
                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
                         for en, _, Wf, *_ in en_items], axis=0) if en_items and sfx_masks is None else None
        sfx_k, sfx_t, sfx_c, speech, source_balloon, repeated_labels, sfx_caption, sfx_paired = sfx_masks or sfx_keep(
            th_gray, src_words,
            [w for ws in words for w in (ws or [])] if words else None,
            en_src_pos(words, affines), en_src_lines(words, affines),
            en_boxes=en_src_boxes(words, affines), en_src=sfx_en, want_paired=True,
            want_speech=True, want_source_balloon=True, want_repeated_labels=True, want_caption=True)
        source_art = np.zeros_like(source_balloon)
        label_only = set()
        donor_labels = []
        # These page-wide masks are shared by both halves of a spread.
        source_balloon = source_balloon.copy()
        speech = speech.copy()
    for j, (en, en_sr, Wf, Ws, S, a) in enumerate(en_items):
        source = out
        excluded = exclude[j] if exclude else None
        src_rects = [((S * (b["x"] + b["w"] / 2), S * (b["y"] + b["h"] / 2)), (S * b["w"], S * b["h"]),
                      float(np.degrees(b.get("r", 0)))) for b in src_words] if src_words else None
        ms, field, n_stray, wm, swm = text_mask_small(a, en, Ws, local=local, stray=stray,
                                                 words=words[j] if words else None, want_words=True,
                                                 src_rects=src_rects,
                                                 exclude=excluded)
        stray_added += n_stray
        mask = cv2.resize(ms, (Wd, H), interpolation=cv2.INTER_LINEAR)
        if sfx_k is not None:  # the source's own translated sound effects stay as printed
            original_mask = mask
            en_words = words[j] if words else None
            angled, printed = angled_lettering(en_words, Wf, src_words, (H, Wd))
            if printed:
                # A slanted sentence can include a read extending into a
                # neighbouring effect balloon. Never reopen its printed core.
                angled &= ~sfx_c
                source_balloon &= ~angled
                source_art &= ~angled
                speech |= angled
            displaced = np.zeros_like(mask)
            k_j, t_j, e_j, p_j, erased_words = en_sfx_labels(
                sfx_k, sfx_t, [w for w in en_words or [] if id(w) not in printed], Wf,
                sfx_c, src_words, repeated_labels=repeated_labels,
                page=th_gray, paired=sfx_paired, displaced=displaced, label_only=label_only)
            if en_words and src_words:
                aligned_boxes = en_src_boxes([en_words], [Wf])
                sounds = {box for _, box in paired_sounds(src_words, aligned_boxes)}
                for word, box in zip(en_words, aligned_boxes):
                    if box not in sounds:
                        continue
                    x, y, w, h, _ = box
                    region = np.s_[max(0,int(y-.72*h)):int(y+.72*h),max(0,int(x-.61*w)):int(x+.61*w)]
                    e_j[region] |= ~sfx_t[region]
                    erased_words.add(id(word))
            mask, jp = drop_sfx(mask, k_j, sfx_t | t_j, t_j, p_j, en_line_mask(en_words, Wf, (H, Wd)))
            # Build the English line mask from the reads still eligible for paste ("GONG" is erased).
            en_ln = sfx_english_line_mask([w for w in en_words or [] if id(w) not in erased_words], Wf, k_j)
            # Classified source dialogue must be fully covered outside mapped English lines so its
            # outer OCR strokes do not survive when the editions reflow a paragraph. The synth
            # rebuild below fills that hole from the source print and aligned donors.
            mask[sfx_t & ~en_ln] = 255
            dropped = (original_mask > 127) & (mask <= 127) & en_ln
            # Drop the English effect label but leave the old credit in the rebuild mask.
            # Restoring source pixels here would print a fragment of the credit twice.
            jp |= e_j | (displaced > 0)
            # A donor label over source lettering has no eligible English pixels left to
            # paste. Clear its mask as well as its guide, otherwise the donor's white edge
            # can bleed back over the restored source line.
            mask[e_j] = 0
            mask, unread_exterior = unread_sfx(mask, th, en, Wf, en_words, sfx_t, source_balloon, erased_words)
            if en_words:
                guide = cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), Wf, (Wd,H),
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
                redraw, repeated = repeated_redraws(en_words, Wf, th_gray, guide, sfx_t)
                erased_words |= repeated
                unread_exterior |= redraw
                mask[redraw] = 0
            if suppressed is not None:
                donor_labels.append(([w for w in en_words or [] if id(w) in erased_words], Wf))
            source_art |= unread_exterior
            mask = unlettered_effect(mask, th, en, Wf, en_words, sfx_t)
            mask, gone = matched_en_lines(mask, sfx_k, src_words, en_words, Wf)
            jp |= gone
            # A nearby effect's mask can reach into a dialogue balloon. Give the whole balloon
            # back to the transplanter, including unread letters and marks between OCR boxes.
            mask[speech] = original_mask[speech]
            source_art |= balloon_sfx_exterior(th_gray, original_mask, mask, k_j, sfx_t, t_j, p_j,
                                               source_balloon)
            source_art &= ~angled
            mask[source_balloon] = 0
            jp &= ~(speech | source_balloon)
            # A kept effect's box can extend inside a lettered balloon (DUUR beside "BEH...!!").
            # Restore the English line inside that rim, clear of the kept effect's own strokes.
            restore_dialogue = None
            paste_dialogue = None
            seeds = dropped & k_j
            if seeds.any():
                inside = lettered_balloon_interior(th_gray, en_ln, sfx_t, source_balloon, seeds, rim=4)
                if inside.any():
                    effect_ink = cv2.dilate((sfx_c & (th_gray < 200)).astype(np.uint8),
                                             np.ones((5, 5), np.uint8)) > 0
                    interior = inside & en_ln & ~(effect_ink | source_art | e_j | gone)
                    restore_dialogue = dropped & interior
                    rim = cv2.dilate(restore_dialogue.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                    paste_dialogue = rim & interior
            kept = ((original_mask > 127) & (mask <= 127)) | sfx_k | jp
            kept &= ~(cv2.dilate(p_j.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            kept |= source_balloon
            en_ln &= ~k_j
        en_w = warp_lettering(en, en_sr, Wf, S, (Wd, H))
        # without --sr en_w already is the Lanczos page; with it, keep a Lanczos copy as well
        en_l = warp_lettering(en, None, Wf, S, (Wd, H)) if en_sr is not None else None
        v = cv2.warpAffine(np.full(en.shape[:2], 255, np.uint8), Wf, (Wd, H),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        shifts = ()
        if field is not None:
            # the field lives in TH-small coords: /S gives TH full-res px, so it lands on en_w
            fdx, fdy, used, total, mx = field
            dx = cv2.resize(fdx, (Wd, H), interpolation=cv2.INTER_CUBIC) / S
            dy = cv2.resize(fdy, (Wd, H), interpolation=cv2.INTER_CUBIC) / S
            en_w = shift_remap(en_w, dx, dy, value=(255, 255, 255))
            if en_l is not None:
                en_l = shift_remap(en_l, dx, dy, value=(255, 255, 255))
            v = shift_remap(v, dx, dy, interp=cv2.INTER_NEAREST)
            shifts = (dx, dy)
            stats.append((mx, used, total))
        if excluded:
            omitted = warp_exclusions(en.shape[:2], excluded, Wf, (Wd, H), *shifts)
            mask[omitted] = 0
            v[omitted] = 0
        if proof is not None:
            # Before levels, sharpening, SR selection and edge reconstruction.
            original = cv2.cvtColor(en_l if en_l is not None else en_w, cv2.COLOR_BGR2GRAY)
        if sfx_k is not None and displaced.any():
            crossing = crossing_strokes(cv2.cvtColor(en_w, cv2.COLOR_BGR2GRAY), displaced,
                                        sfx_caption, en_ln, sfx_c)
            if crossing is not None:
                en_w[crossing] = 255
                if en_l is not None:
                    en_l[crossing] = 255
        # whole English glyphs: the mask comes from where the editions differ and Lens's lines, so
        # a letter of a line Lens missed that runs past the source's lettering is cut at its edge
        # ("HA HA" in a bubble, OP 1197 p3). A glyph mostly inside the mask goes in whole
        g_ = cv2.cvtColor(en_w, cv2.COLOR_BGR2GRAY)
        gi = (g_ < 110).astype(np.uint8)
        if excluded:
            gi[omitted] = 0
        gn, glab, gst, _ = cv2.connectedComponentsWithStats(gi, connectivity=8)
        if gn > 1:
            mk = mask > 127
            inside = np.bincount(glab[mk], minlength=gn)
            area = gst[:, cv2.CC_STAT_AREA]
            glyph = (gst[:, cv2.CC_STAT_WIDTH] < 90) & (gst[:, cv2.CC_STAT_HEIGHT] < 90)
            part = glyph & (inside > 0.5 * area) & (inside < area)
            part[0] = False
            if part.any():
                add = cv2.dilate(part[glab].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                if excluded:
                    add &= ~omitted
                if sfx_k is not None:
                    add &= ~sfx_k & ~kept
                mask = np.where(add, np.maximum(mask, 255), mask).astype(mask.dtype)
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
            # The edge pass needs the unsharpened version of the same pixels.
            # Keep the model out of regions rejected for textured backgrounds.
            np.copyto(en_w, en_l, where=(~choice)[..., None])
            # the Lens patch reads en_all: Lanczos everywhere, the model only inside flat regions
            en_all[v > 0] = en_lc[v > 0]
            sel = (v > 0) & choice
            en_all[sel] = en_c[sel]
        # A block the page border cuts (the English page is the wider scan) is slid in whole: its
        # lettering is re-warped at the slide, so the letters land whole and the hole's rebuild
        # fills the strip they leave behind (Spy x Family 144 p10's monologue).
        # Edge placement moves the output boxes. Matching another printing
        # and measuring reframed type both require the native coordinates.
        native_words = {id(b): b.copy() for b in words[j]} if sfx_k is not None and words and words[j] else {}
        for nx, ny, quads, others, idx in edge_blocks(words[j] if words else None, Wf, (Wd, H)):
            if all(same_drawing(th, en_c, (*q.min(axis=0), *q.max(axis=0))) for q in quads):
                continue  # The page border cuts the drawing, a name on a cap (One Piece 1161 p13), and no text.
            Wfs = Wf.copy()
            Wfs[:, 2] -= nx * Wfs[:, 0] + ny * Wfs[:, 1]
            slid = warp_lettering(en, en_sr, Wfs, S, (Wd, H))
            if shifts:
                slid = shift_remap(slid, *shifts, value=(255, 255, 255))
            if proof is not None:
                raw_slide = slid
                if en_sr is not None:
                    raw_slide = warp_lettering(en, None, Wfs, S, (Wd, H))
                    if shifts:
                        raw_slide = shift_remap(raw_slide, *shifts, value=(255, 255, 255))
            slid = clean_lettering(slid, sharpen=en_l is None)
            reg = np.zeros(th.shape[:2], np.uint8)
            for q in quads:
                cv2.fillPoly(reg, [np.round(q).astype(np.int32)], 1)
            # Lens leaves trailing punctuation and a stroke's ends outside its box.
            reg = cv2.dilate(reg, np.ones((21, 21), np.uint8))
            # Protect other lines where they are and where the shifted sample would copy them
            # (HOLDING and HANA in a balloon over the ticker). Allow a pixel for interpolation.
            other_lines = np.zeros_like(reg)
            for q in others:
                cv2.fillPoly(other_lines, [np.round(q).astype(np.int32)], 1)
                cv2.fillPoly(other_lines, [np.round(q + (nx, ny)).astype(np.int32)], 1)
            reg = (reg > 0) & (cv2.dilate(other_lines, np.ones((3, 3), np.uint8)) == 0)
            ys, xs = np.nonzero(reg)
            if not len(xs):
                continue
            sl = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            reg = reg[sl]
            # the block as the English edition prints it, slid: its letters, their glow and its art
            # move together, so nothing of the old line is left to paste or to rebuild round
            en_c[sl][reg] = slid[sl][reg]
            if proof is not None:
                original[sl][reg] = cv2.cvtColor(raw_slide[sl], cv2.COLOR_BGR2GRAY)[reg]
            for i in idx:  # the lines' own boxes move with them (reading order, punctuation restore)
                words[j][i]["x"] -= nx * S
                words[j][i]["y"] -= ny * S
            en_all[v > 0] = en_c[v > 0]
        if sfx_k is not None and en_sr is None:
            # A foreshortened sign can be unreadable to OCR in English even
            # though its source lines occupy an enclosed sliver of paper.
            _, groups, boxes, _ = cv2.connectedComponentsWithStats(speech.astype(np.uint8))
            narrow = (boxes[:, 3] > 1.6 * boxes[:, 2]) & (boxes[:, 2] * S < 32)
            narrow[0] = False
            extra = narrow[groups] & (original_mask > 127) if narrow.any() else False
            upscale_small_print(en_c, en, Wf, shifts, (angled | extra) & (v > 0))
        if sfx_k is not None and printed:
            extend_cut_lines(en_c, v, angled)
            # Fine hand lettering contains many intermediate greys. Preserve the
            # complete print instead of treating the thinner strokes as screentone.
            mask[angled & (v > 0)] = 255
            en_all[angled] = en_c[angled]
        en_valid |= v
        if curve:
            lut = tone_curve(th, en_c, v, mask)
            if lut is not None:
                en_c = cv2.LUT(en_c, lut)
        if tone:
            en_c = tone_match(en_c, th, mask, v, full > 0)
        if excluded:
            # Keep the plate out of the English guide and the feather around nearby lettering.
            en_c[omitted] = source[omitted]
        if sfx_k is not None and paste_dialogue is not None:
            en_ln |= paste_dialogue
        compose = os.environ.get("MT_COMPOSE") or ("synth" if rebuild else "old")
        punctuation_guide = en_c
        sfx_art = sfx_paper = None
        if sfx_k is not None and jp.any():
            # the English page's Japanese effect under source dialogue: erased from the English
            # guide, so neither the paste nor a donor that agrees with it (Thai prints it too)
            # brings it back next to the source's translated effect
            eg_ = cv2.GaussianBlur(cv2.cvtColor(en_c, cv2.COLOR_BGR2GRAY), (0, 0), 1)
            # (only where the source has no art of its own: its ink outside its dialogue is art)
            tg_ = cv2.GaussianBlur(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY), (0, 0), 1)
            art = cv2.dilate(((tg_ < 160) & ~sfx_t).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            # (thick ink both editions print is art, such as the Japanese effect's own strokes;
            # thin shared ink is two editions' letters crossing)
            shared = cv2.morphologyEx(((tg_ < 100) & (eg_ < 100)).astype(np.uint8), cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            shared = cv2.dilate(shared, np.ones((11, 11), np.uint8)) > 0  # (and its edges, a few px off)
            # (and only on plain paper: an inpaint over screentone or solid black is a smudge)
            bx = lambda m_: cv2.boxFilter(m_.astype(np.float32), -1, (31, 31))
            paper = (bx((eg_ > 60) & (eg_ < 200)) < 0.25) & (bx(eg_ <= 60) < 0.45)
            # a matched English label's own box is exact: its ink goes wherever it sits
            foreign_ink = jp & (eg_ < 200) & ~art & (paper | e_j) & ~shared
            if displaced.any():
                # Crossing strokes of two unrelated lines can look like shared art. Take
                # whole label glyphs, leaving the larger drawn effect outside the box.
                n, labels, shapes, _ = cv2.connectedComponentsWithStats((eg_ < 200).astype(np.uint8))
                hit = np.bincount(labels[displaced > 0], minlength=n)
                contained = hit >= 0.95 * shapes[:, cv2.CC_STAT_AREA]
                contained[0] = False
                foreign_ink[displaced > 0] = contained[labels[displaced > 0]]
            # (never an English line's letters, which are the paste: "AAGH!!!", "HAB-" on OP 1197
            # p8; only a label taken for a kept effect is foreign there)
            foreign_ink &= ~en_ln
            overlap = foreign_ink & (mask > 127)
            if overlap.any():
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                jink = cv2.dilate(overlap.astype(np.uint8), kernel)
                if compose == "synth":
                    # Require dialogue-sized source strokes (an oversized effect can be read as prose).
                    source_ink = cv2.dilate(((tg_ < 160) & sfx_caption).astype(np.uint8), kernel) > 0
                    caption_ink = source_ink & ~(speech | source_balloon | sfx_c)
                    near_caption = cv2.dilate(caption_ink.astype(np.uint8),
                                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
                    crossing = overlap & near_caption & ~e_j
                    if crossing.any():
                        # Erase the whole stroke beside a caption so its cut end cannot bleed
                        # into the paper (the Japanese effect next to "GOHN").
                        _, strokes = cv2.connectedComponents(foreign_ink.astype(np.uint8))
                        complete = cv2.dilate(np.isin(strokes, np.unique(strokes[crossing])).astype(np.uint8), kernel)
                        jink |= complete
                        sfx_art = (complete > 0) & jp & ~source_ink & ~en_ln
                        # Caption strokes on plain paper can look like a glow on the grown
                        # screen mask. Clear just the glyphs and restore the paper between them.
                        size = 2 * (SY_GLOW_NEAR + 4) + 1
                        near_effect = cv2.dilate(crossing.astype(np.uint8),
                                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
                        sfx_paper = near_effect & (bx((tg_ > 245) | source_ink) > 0.96) & paper
                        sfx_paper &= (original_mask > 127) & ~(p_j | t_j | speech | source_balloon | sfx_c | en_ln)
                if paste_dialogue is not None:
                    jink[paste_dialogue] = 0
                en_c = cv2.inpaint(en_c, jink, 5, cv2.INPAINT_TELEA)
                if sfx_art is not None:
                    en_c[sfx_art] = source[sfx_art]
            if compose == "synth":
                # A white outline can cross the erase boundary over solid ink (kana on a sleeve).
                dark = cv2.GaussianBlur(tg_, (0, 0), 1.7) < 40
                bright = (eg_ > 65) & ~en_ln
                n, labels, shapes, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
                in_effect = np.bincount(labels[jp], minlength=n)
                crossing = np.bincount(labels[mask > 127], minlength=n)
                black_support = np.bincount(labels[dark], minlength=n)
                area = shapes[:, cv2.CC_STAT_AREA]
                erase = (in_effect > 0.5 * area) & (black_support > 0.65 * area) & (crossing > 0)
                erase[0] = False
                if erase.any():
                    rim = cv2.dilate(erase[labels].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                    black = cv2.erode(th_gray, np.ones((11, 11), np.uint8))
                    restore = rim & (black < 40) & ~(en_ln | speech | source_balloon)
                    en_c = en_c.copy()
                    en_c[restore] = black[restore, None]
        if sfx_k is not None and source_art.any():
            # Keep the differing art out of the blend, after the tone curve has treated it as a patch.
            mask[source_art] = 0
            kept |= source_art
        if compose == "old":
            alpha = cv2.GaussianBlur(mask, (0, 0), 1.5 / S).astype(np.float32)[..., None] / 255
        else:
            alpha = local_alpha(th, en_c, mask, v)
            if compose == "synth":
                colour_block = colour_letter_block(th, en_c, mask, v)
                up = lambda m_: (cv2.resize(m_, (Wd, H), interpolation=cv2.INTER_LINEAR) > 127) & \
                    (~kept if sfx_k is not None else True) if m_ is not None else None
                filled, hole, letter, opaque, marks = synth_holes(out, en_c, alpha, up(wm), up(swm), donors)
                out = (out * (1 - hole[..., None]) + filled * hole[..., None]).astype(np.uint8)
                # elsewhere the English page only brings its lettering; the rest stays source print
                soft_letter = cv2.GaussianBlur(letter.astype(np.float32), (0, 0), 1.0)
                # English letters take the whole (soft) mask, not only where the blurred editions
                # differ: an ellipsis dot on screentone barely moves the blurred average
                msoft = cv2.GaussianBlur(mask, (0, 0), 1.5 / S).astype(np.float32) / 255
                alpha = np.maximum(alpha, msoft)
                # A neighbouring hole's feather can leave source ink showing through an English
                # glyph or its counter. Keep the selected English pixels opaque on solid print.
                paste = opaque & (hole > 0) & (alpha >= 0.995)
                # Paper at the feather must cover the whole old glyph (punctuation under new text).
                eng_gray = cv2.cvtColor(en_c, cv2.COLOR_BGR2GRAY)
                src_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
                solid_paste = opaque & (alpha > 0.05) & (v > 0)
                paste |= solid_paste & (eng_gray >= 248) & (src_gray < 245)
                if sfx_k is not None and jp.any():
                    # Solid ink also covers the old caption rim beside an erased effect.
                    caption_rim = cv2.dilate(sfx_caption.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                    paste |= solid_paste & jp & caption_rim & ~(sfx_c | en_ln) & (eng_gray <= 12) & (src_gray > 16)
                alpha *= soft_letter
                alpha *= 1 - hole
                alpha[paste] = 1
            alpha = alpha[..., None]
        if sfx_k is not None:
            if compose == "synth" and p_j.any():
                # A kept effect can clip paper between English lines (the marks beside LOWER).
                lost_paper = (original_mask >= 250) & (mask < 250) & (v > 0)
                lost_paper &= ~(k_j | e_j | gone | source_art | source_balloon)
                lost_paper &= (eng_gray >= 248) & (th_gray < 245)
                if lost_paper.any():
                    inside = lettered_balloon_interior(th_gray, p_j, sfx_t, source_balloon, p_j, rim=4)
                    restore = lost_paper & inside
                    alpha[restore] = 1
                    full[restore] = 255
            # Use the English paper as well as its letters here. A donor can bring back part
            # of a different edition's letter on the paper.
            alpha[speech & (original_mask >= 250) & (v > 0)] = 1
            if printed:
                alpha[angled & (v > 0)] = 1
            if paste_dialogue is not None:
                # Use the balloon's English ink and paper after the synth art rebuild.
                fixed = np.where(restore_dialogue, original_mask, mask)
                soft = cv2.GaussianBlur(fixed, (0, 0), 1.5 / S)
                paste_dialogue &= v > 0
                alpha[paste_dialogue, 0] = np.maximum(alpha[paste_dialogue, 0], soft[paste_dialogue] / 255)
            clipped = dropped & sfx_k
            if clipped.any():
                display = display_line_paper(th_gray, clipped, sfx_c, sfx_t, en_words, Wf)
                display &= (v > 0) & ~(e_j | gone | source_art | source_balloon)
                alpha[display, 0] = np.maximum(alpha[display, 0], original_mask[display] / 255)
                full[display] = np.maximum(full[display], original_mask[display])
                # A credit line or a title runs on across a kept effect's margin: the whole line
                # is pasted, its letters on top of the effect where they cross (Ichi 107 p0's
                # "Story by Osamu Nishi  Art by Shiro Usazaki" cut at the kept ZUAH).
                letters = display_line_letters(clipped, en_words, Wf, (H, Wd))
                letters &= (v > 0) & ~(e_j | gone | source_art | source_balloon)
                alpha[letters, 0] = np.maximum(alpha[letters, 0], original_mask[letters] / 255)
                full[letters] = np.maximum(full[letters], original_mask[letters])
        if words and words[j]:
            reads = [w for w in words[j] if LATIN.search(w["text"])
                     and (sfx_k is None or id(w) not in erased_words)]
            paste = (alpha[..., 0] > 0.95) & (v > 0) & (mask > 127)
            if sfx_k is not None:
                paste &= ~(kept | source_art | angled | e_j | gone)
            letter_opaque = render_letter_edges(en_c, en_w, paste,
                                                word_boxes_small(reads, Ws, field), S,
                                                en if en_sr is None else None, Wf, shifts)
            alpha[letter_opaque] = 1
        if master_pass and proof is not None and words and words[j]:
            import caption_layers
            import visual_qa
            refs, records = master_pass
            blocked = v == 0
            if sfx_k is not None:
                blocked |= kept | source_art | angled | e_j | gone | source_balloon | sfx_c
            boxes = [visual_qa.line_box(rect, S, original.shape)
                     for rect in word_boxes_small(reads, Ws, field)]
            clean, used, record = caption_layers.master(
                visual_qa.gray(th), original, en_c, alpha[...,0], [b for b in boxes if b],
                blocked, refs, sys.modules[__name__], hole if compose == "synth" else None)
            out[used] = clean[used,None]
            alpha[used] = 0
            proof.mark_reference_art(used)
            records.append(record)
        shown = alpha[..., 0] > 0
        share = alpha[shown]
        blended = out.astype(np.uint8)
        blended[shown] = out[shown] * (1 - share) + en_c[shown] * share
        out = blended
        # A kept source label can overlap a donor label that was removed from the
        # English guide. Restore the source pixels in that narrow overlap so the
        # ownership decision does not leave a pale inpainted patch.
        if sfx_k is not None and e_j is not None and e_j.any():
            out[e_j] = source[e_j]
        if compose == "synth" and SY_RESTYLE and donors and src_rects and words and words[j]:
            eligible = np.where(~(kept | speech), mask, 0) if sfx_k is not None else mask
            rebuild_display_lines(out, source, en_c, eligible, src_rects,
                                  word_boxes_small(words[j], Ws, field), S, donors, marks | opaque)
        if sfx_art is not None:
            out[sfx_art] = source[sfx_art]
        if sfx_paper is not None:
            replace = sfx_paper & source_ink
            out[sfx_paper & ~source_ink] = source[sfx_paper & ~source_ink]
            if replace.any():
                # (lettering in dialogue strokes only, the caption's leftover dots: never an
                # effect's heavy strokes, "DO" on OP 1197 p13)
                gn_, glyphs = cv2.connectedComponents(source_ink.astype(np.uint8))
                stroke_ = cv2.distanceTransform(((tg_ < 160) & sfx_t).astype(np.uint8), cv2.DIST_L2, 5)
                heavy = np.zeros(gn_, np.float32)
                np.maximum.at(heavy, glyphs.ravel(), stroke_.ravel())
                hit_ = np.unique(glyphs[replace])
                hit_ = hit_[(hit_ > 0) & (heavy[hit_] < 6)]
                erase = np.isin(glyphs, hit_).astype(np.uint8)
                replace &= erase > 0
                clean = cv2.inpaint(source, erase, 5, cv2.INPAINT_TELEA)
                out[replace] = clean[replace]
        if sfx_k is not None and restore_dialogue is not None:
            mask = fixed
        if compose == "synth":
            restore_straight_rules(out, source, g_, mask)
            protected = (sfx_c | sfx_t | source_art | source_balloon | e_j | gone) if sfx_k is not None else None
            punctuation_rects = word_boxes_small([w for w in words[j] or [] if LATIN.search(w["text"])],
                                                  Ws, field) if words else []
            # Use the guide from before effect erasure (the caption ending in a separate "!!").
            restore_punctuation(out, source, punctuation_guide, mask,
                                original_mask if sfx_k is not None else mask, v > 0, protected,
                                punctuation_rects, S)
            if sfx_k is not None and donors and src_words:
                allowed = sfx_caption & (mask > 127) & (v > 0) & ~(sfx_c | source_art | source_balloon | jp)
                caption_underprint(out, th_gray, g_, allowed, en_ln | speech, donors,
                                   sfx_c | source_art | source_balloon | jp | speech | (v == 0))
            if colour_block.any():
                # A block printed in colour is pasted whole in colour: the grey letter composite
                # and the hole rebuild only approximate its tint (the Dandadan logo).
                lettering = en_line_mask(words[j], Wf, (H, Wd)) if words and words[j] else None
                out[colour_block] = colour_block_paste(th, en_c, colour_block, mask, v, lettering)[colour_block]
            if sfx_k is not None:
                restore_clipped_balloon_paper(out, source, th_gray, g_, original_mask, mask, sfx_t,
                                             en_ln, v > 0, protected)
                restore_resized_balloon_paper(out, source, th_gray, g_, punctuation_guide, mask,
                                             sfx_t, en_ln, v > 0, protected)
        notice = None
        notice_reads = {}
        if sfx_k is not None and en_words:
            # Tiny handwritten labels on screened documents lose strokes to
            # inpainting. Keep their native antialiasing through the final blend.
            native = document_labels(en_words, Wf, (H, Wd))
            if native is not None:
                native &= (v > 0) & ~(sfx_c | e_j | source_balloon | source_art)
                small_print = (en_l if en_l is not None else en_w).copy()
                upscale_small_print(small_print, en, Wf, shifts, native)
                out[native] = small_print[native]
                mask[native] = 255
                notice = clipped_notice(th_gray, en, Wf, en_words, src_words)
                if notice:
                    (x0, x1, end), (u, r, top, last) = notice
                    sl = np.s_[:end, x0:x1]
                    if not v[sl].all() or (sfx_c | e_j | source_balloon | source_art)[sl].any():
                        notice = None
                    else:
                        size = (x1-x0, end)
                        raw = cv2.resize(en[top:last,u:r], size, interpolation=cv2.INTER_CUBIC)
                        repeat = repeat_notice(en, notice[1], native_words.values(), notice_sources, size)
                        if repeat is not None:
                            out[sl], readings = repeat
                            notice_reads = {key: readings[id(b)] for key,b in native_words.items()
                                            if id(b) in readings}
                        elif en_sr is None:
                            out[sl] = raw
                        else:
                            f = en_sr.shape[1]/en.shape[1]
                            hi = en_sr[round(top*f):round(last*f),round(u*f):round(r*f)]
                            out[sl] = cv2.resize(hi, size, interpolation=cv2.INTER_AREA)
                        mask[sl] = 255
                        if proof is not None:
                            original[sl] = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        if excluded:
            out[omitted] = source[omitted]
            mask[omitted] = 0
        if proof is not None:
            eligible_words = [w for w in (words[j] or []) if sfx_k is None or id(w) not in erased_words] if words else []
            rects = word_boxes_small(eligible_words, Ws, field)
            if notice:
                # Compare the reframed lettering to the raw donor with the
                # same geometry, independently of the upscaler.
                sx, sy = (r-u)/(x1-x0), (last-top)/end
                local = np.array([[sx/S, 0, u-sx*x0], [0, sy/S, top]], dtype=np.float64)
                for idx, word in enumerate(eligible_words):
                    word = native_words[id(word)]
                    if u <= word["x"]+word["w"]/2 < r and word["y"]+word["h"]/2 < last:
                        rects[idx] = word_boxes_small([word], local)[0]
            keep = (kept | source_art | source_balloon | e_j | gone) if sfx_k is not None else None
            proof.add(original, v, zip((notice_reads.get(id(w), w["text"]) for w in eligible_words), rects),
                      S, keep, omitted if excluded else None)
        full = np.maximum(full, mask)
    if sfx_k is not None:
        # Use the original print in source-selected balloons and around the rim of translated
        # balloons next to a kept effect, including pixels reached by a neighbouring feather.
        # The blend can feather a neighbouring caption into the edge of
        # a retained effect. Only restore its core and a small print rim.
        rim = cv2.dilate(sfx_c.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        protected = source_balloon | source_art | (rim & sfx_k & ~(speech | sfx_t))
        out[protected] = th[protected]
        restored = set()
        if words and label_only:
            for ws, (_, _, affine, *_) in zip(words, en_items):
                labels = [w for w in ws or () if id(w) in label_only]
                if labels:
                    restored |= isolated_dark_labels(out, th, en_all, labels, affine, sfx_t | sfx_c, full)
        for erased, affine in donor_labels:
            suppressed.extend(en_src_boxes([[w for w in erased if id(w) not in restored]], [affine]))
        clear_caption_ellipsis(out, th_gray, en_all, en_valid, src_words, sfx_caption, sfx_c)
    if debug is not None:
        dbg = th.copy()
        sel = full > 127
        dbg[sel] = (dbg[sel] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        cv2.imwrite(str(debug), dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if stray and page is not None:
        print(f"stray glyphs: page {page:03d}, {stray_added} added")
    return out, en_all, en_valid, full, stats, (tuple(sr_regions) if sr_regions else None)


THAI = re.compile("[\u0e00-\u0e7f]")
CYRILLIC = re.compile("[\u0400-\u04ff]")
LENS = Path(__file__).with_name("lens_scan.mjs")
LENS_VERSION = "3631020ff952885f777f6066123e30e444d808bc"  # Part of every cache name. Change it when lens_scan.mjs reads anything differently.
# Lens results per image, keyed by the pixels sent and the scan script: a rerun of a chapter reads
# no page twice (and gets the same lines: Lens itself varies a little between calls).
# MT_LENS_CACHE= (empty) turns it off.
PAGE_WORKERS = max(1, int(os.environ.get("MT_PAGE_WORKERS", 3)))  # pages composited at once (RAM: ~1-2 GB each)
REFINE_WORKERS = max(1, int(os.environ.get("MT_REFINE_WORKERS", 4)))  # pages ECC-aligned at once (little RAM)


def _pack_img(img):
    """A finished page's arrays kept for the leftover pass, PNG-compressed (lossless): a long
    chapter otherwise holds ~40 MB a page until the end."""
    return cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]


def _unpack_img(buf):
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
LENS_CACHE = os.environ.get("MT_LENS_CACHE", str(Path.home() / ".cache" / "mangatransplant" / "lens"))


class EnglishWords:
    """Lens-OCR the English pages, upscaled `scale`x so small sound effects are read.

    Runs in the background (node subprocess) while the pages are upscaled; `result()` waits and
    returns {path: [Latin-script line boxes in EN px, with rotation r]}, or None if Lens failed.
    """

    def __init__(self, paths, scale=2, script=LATIN):
        import tempfile
        self.scale = scale
        self.script = script
        self.kana = {}
        self.punctuation = {}
        self.found = None
        self.dir = tempfile.TemporaryDirectory(prefix="mt_words_")
        self.ups = {}
        self.hits, self.keys = {}, {}
        cache = Path(LENS_CACHE) if LENS_CACHE else None
        tag = bytes.fromhex(LENS_VERSION)

        def prepare(i, p):
            """Whether the page has to be read, or its text is known."""
            up = str(Path(self.dir.name) / f"{i:03d}.png")
            img = read(p)
            if scale != 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            self.ups[up] = p
            if cache:
                key = cache / (hashlib.sha1(tag + str(img.shape).encode() + img.tobytes()).hexdigest() + ".json")
                try:
                    self.hits[up] = json.loads(key.read_text())
                    return
                except (OSError, ValueError):
                    self.keys[up] = key
            cv2.imwrite(up, img)
            todo.append(up)

        todo = []
        paths = list(paths)
        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(prepare, range(len(paths)), paths))
        # In the order of the pages again.
        todo.sort()
        self.ups, self.hits, self.keys = (dict(sorted(d.items())) for d in (self.ups, self.hits, self.keys))
        self.out = open(Path(self.dir.name) / "words.json", "w+")
        self.proc = subprocess.Popen(["node", str(LENS), *todo], stdout=self.out,
                                     stderr=subprocess.PIPE, text=True, cwd=LENS.parent) if todo else None

    def result(self):
        if self.found is not None:
            return self.found or None
        self.found = self._result() or {}
        return self.found or None

    def _result(self):
        data = dict(self.hits)
        try:
            if self.proc is not None:
                _, err = self.proc.communicate()
                if self.proc.returncode != 0:
                    print(f"lens word pass failed, skipping: {err.strip()[-300:]}", file=sys.stderr)
                    return None
                self.out.seek(0)
                new = json.load(self.out)
                for up, segs in new.items():
                    # a page with a failed tile is partial: read again next time
                    if f"of {up} failed" in err:
                        print(f"lens word pass failed on {self.ups[up]}", file=sys.stderr)
                        continue
                    data[up] = segs
                    if up in self.keys:
                        try:
                            self.keys[up].parent.mkdir(parents=True, exist_ok=True)
                            tmp = self.keys[up].with_suffix(".tmp")
                            tmp.write_text(json.dumps(segs))
                            tmp.replace(self.keys[up])
                        except OSError:
                            pass
        finally:
            self.out.close()
            self.dir.cleanup()
        sc = self.scale
        def select(script):
            return {self.ups[up]: [{"text": t["text"], "x": t["x"] / sc, "y": t["y"] / sc, "w": t["w"] / sc,
                                    "h": t["h"] / sc, "r": t.get("r", 0)} for t in segs if script.search(t["text"])]
                    for up, segs in data.items()}
        # Keep the original OCR evidence separate from the Latin lines eligible for paste.
        if sc > 1:
            self.punctuation = select(re.compile(r"^[?!？！… .]+$"))
            # Lens often inserts spaces between kana glyphs
            # ("タ ツ キ バ ン ク").
            self.kana = select(re.compile(r"(?:[ぁ-ゖァ-ヺ]\s*){2,}"))
        return select(self.script)


def foreign_words(paths):
    """The lines read on the pages of a foreign edition, and the script it is written in.

    Drawings and Japanese effects are misread in all scripts, so only that of most letters counts.
    """
    scripts = (LATIN, THAI, CYRILLIC)
    found = EnglishWords(paths, scale=1, script=re.compile("|".join(s.pattern for s in scripts))).result()
    if not found:
        return found, LATIN
    letters = lambda s: sum(len(s.findall(r["text"])) for rows in found.values() for r in rows)
    script = max(scripts, key=letters)
    found = {p: [r for r in rows if script.search(r["text"])] for p, rows in found.items()}
    for p, rows in found.items():
        if any(on_end(r) or SRC_END.search(r["text"]) for r in rows):
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            found[p] = whole_end_lines(gray, upright(rows, gray))
    return found, script


def on_end(row):
    """Whether a line runs up or down the page."""
    return abs(np.sin(row.get("r", 0) or 0)) >= 0.94 and row["w"] >= 2 * row["h"]


def upright(rows, gray=None):
    """The rows with those which run up or down the page cut into pieces as high as their letters.

    Their box is that of the line before it is turned, so it lies across the page, where nothing of it stands.
    A star or another sign before the first letter is not read, but belongs to the line.
    """
    out = []
    for r in rows:
        if not on_end(r):
            out.append(r)
            continue
        size, count = r["h"], max(1, round(r["w"] / r["h"]))
        x, top, step = r["x"] + r["w"] / 2 - size / 2, r["y"] + size / 2 - r["w"] / 2, r["w"] / count
        out += [dict(r, x=x, y=top + k * step, w=size, h=step, r=0) for k in range(count)]
        for y in (top - 1.1 * size, top + r["w"]) if gray is not None else ():
            a, b, m = max(0, round(x)), max(0, round(y)), round(0.25 * size)
            sign = gray[b : round(y + 1.1 * size), a : round(x + size)]
            sides = [gray[b : round(y + 1.1 * size), k : k + m] for k in (max(0, a - m), round(x + size))]
            if sign.size and (sign < 110).mean() > 0.04 and all(k.size and k.min() > 200 for k in sides):
                out.append(dict(r, x=x, y=y, w=size, h=1.1 * size, r=0))
    return out


def whole_end_lines(gray, rows):
    """The rows with closing lines as long as they are. Of letters on a drawing often only a part is read.

    The next letters stand at the same height, close by, and in a white keyline of their own.
    """
    if gray is None:
        return rows
    out = []
    for r in rows:
        if not SRC_END.search(r["text"]) or r["y"] < 0.82 * len(gray) or abs(r.get("r", 0) or 0) > 0.1:
            out.append(r)
            continue
        h, left, right = r["h"], r["x"], r["x"] + r["w"]
        top, bottom = max(0, round(r["y"] - 0.5 * h)), round(r["y"] + 1.5 * h)
        band = gray[top:bottom]
        n, labels, stats, _ = cv2.connectedComponentsWithStats((band < 110).astype(np.uint8))
        letters = []
        for k in range(1, n):
            x, y, w, t, size = (int(c) for c in stats[k])
            middle = top + y + t / 2 - r["y"]
            if not (0.3 * h < t < 1.4 * h and w < 2.5 * h and size > 0.03 * h * h and 0.2 * h < middle < 0.9 * h):
                continue
            box = np.s_[max(0, y - 6) : y + t + 6, max(0, x - 6) : x + w + 6]
            mark = (labels[box] == k).astype(np.uint8)
            ring = (cv2.dilate(mark, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(mark, np.ones((5, 5), np.uint8)) == 0)
            if (band[box][ring] > 200).mean() > 0.7:
                letters.append((x, x + w))
        # One mark alone may be drawn, so it has to stand as close as a letter. A word may stand farther off, or
        # behind a letter which a drawn line runs into.
        words = []
        for a, b in sorted(letters):
            if words and a - words[-1][1] < 0.6 * h:
                words[-1] = [words[-1][0], max(b, words[-1][1]), words[-1][2] + 1]
            else:
                words.append([a, b, 1])
        for _ in words:
            for a, b, count in words:
                reach = 2.5 * h if count >= 3 else 0.35 * h
                if a < left and left - reach < b or b > right and a < right + reach:
                    left, right = min(left, a), max(right, b)
        out.append(dict(r, x=left, w=right - left))
    # Other text cannot stand on these letters. A far taller line across them is a slanted effect of small letters,
    # and a margin as wide as its box is high would reach into the drawing beside it.
    ends = [r for r in out if SRC_END.search(r["text"]) and r["y"] >= 0.82 * len(gray) and abs(r.get("r", 0) or 0) <= 0.1]
    across = lambda a, b, k, size: min(a[k] + a[size], b[k] + b[size]) - max(a[k], b[k])
    cut = []
    for r in out:
        size = next((e["h"] for e in ends if r is not e and r["h"] > 2 * e["h"] and across(r, e, "x", "w") > 2 * e["h"]
                     and across(r, e, "y", "h") > 0.5 * e["h"]), None)
        if size is None:
            cut.append(r)
            continue
        wide, down = (max(1, round(r[k] / size)) for k in "wh")
        cut += [dict(r, x=r["x"] + i * r["w"] / wide, y=r["y"] + j * r["h"] / down, w=r["w"] / wide, h=r["h"] / down, r=0, piece=True)
                for j in range(down) for i in range(wide)]
    return cut


# Often only its first letters are read, such as "To be con".
END_PLATE = re.compile(r"to be continue|^\W*to be con(?:t(?:i(?:nu?)?)?)?\W*$|next chapter|continued|final chapter|^\W*the end\W*$", re.I)
# When replacing one English lettering pass with another, the source may retain the
# series logo on the final plate. It is artwork/title branding, not a leftover line.
SAME_LANGUAGE_END_PLATE = re.compile(END_PLATE.pattern + r"|^\W*one\s+piece\W*$", re.I)
# the source edition's own end line ("À suivre !"), which the English plate used to cover;
# "fim" (Portuguese "the end") whole-word only: end_plate still requires a dark plate behind it
# Some print the number of the chapter and "the end" instead, such as "Perburuan ke-103 - Selesai".
SRC_END = re.compile(r"suivre|continuar|continua|fortsetzung|ติดตาม|bersambung|продолжение|còn tiếp|\bfim\b"
                     r"|\d\W{0,4}(?:selesai|fine?|ende?|конец)\b", re.I)
# Any edition's end word where it prints its own end plate ("FIN", "FIM", "À suivre.", the English
# forms): never pasted from a donor (owner: end plates vanish completely).
PLATE_END = re.compile(r"\bfin\b|" + SRC_END.pattern + "|" + END_PLATE.pattern, re.I)



def source_badge(gray):
    """Find the TCB footer by its nested frame and inset title field, even on spreads."""
    h, w = gray.shape
    start = int(.88 * h)
    ink = (gray[start:] < 128).astype(np.uint8)
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE,
                                   offset=(0, start))
    frames, insets = [], []
    for c in contours:
        x, y, a, b = cv2.boundingRect(c)
        if y + b < .97 * h or cv2.contourArea(c) < .72 * a * b:
            continue
        if .18*h < a < .235*h and .042*h < b < .058*h and 3.8 < a/b < 4.6:
            frames.append((x, y, a, b, c))
        if .13*h < a < .17*h and .035*h < b < .05*h and 3 < a/b < 3.85:
            insets.append((x, y, a, b))
    for x, y, a, b, c in frames:
        for i, j, u, v in insets:
            if (.21*a < i-x < .30*a and 0 < x+a-i-u < .09*a and
                    abs((j + v/2) - (y + b/2)) < .07*b and .77*b < v < .94*b):
                mask = np.zeros_like(gray)
                cv2.drawContours(mask, [cv2.convexHull(c)], 0, 1, -1)
                return cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(bool)
    # Sometimes the black rim touches the surrounding art or runs off the page.
    # Require the white field, a dark rim and an illustrated square on its left.
    white, _ = cv2.findContours(1 - ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE,
                                offset=(0, start))
    for c in white:
        x, y, a, b = cv2.boundingRect(c)
        if not (.13*h < a < .165*h and .036*h < b < .047*h and
                3.4 < a/b < 3.8 and y+b > .98*h and cv2.contourArea(c) > .86*a*b):
            continue
        r = round(.1*b)
        left, top, right = x-round(1.25*b), y-r, x+a+r
        if left < 0 or right > w:
            continue
        rim = gray[top+2:y, x+b:x+a-b]
        icon = gray[y:y+b, left:x]
        if (rim < 128).mean() < .7 or not .35 < (icon < 128).mean() < .9:
            continue
        mask = np.zeros_like(gray, dtype=bool)
        mask[top-2:y+b+r+2, max(0, left-2):right+2] = True
        return mask
    return None


def footer_effect(line, group):
    """Conservative evidence for a sound label, not a short shouted reply."""
    text = line['text'].strip()
    token = _label_tok(text)
    # Repeated vowels ("LOOK!!") and repeated cries are common in dialogue.
    # Only permit familiar sound families with independent layout evidence.
    if not re.fullmatch(r'(?:[BDV]O{2,}M+|KABO{2,}M+|WHO{2,}SH+|VRO{2,}M+|'
                        r'B[AE]NG|CL[AI]CK|THU[DM]|DRI+P|PLOP|T[IO]CK|BUZZ+)[!.]+', text):
        return False
    angled = abs(line.get('r', 0)) > .1
    if angled and re.search(r'([AEIOU])\1', token) and line in _en_lone(group):
        return True
    # Two labels at different heights, at least one tilted. Duplicated OCR
    # from neighbouring tiles is not independent evidence.
    return any(_label_tok(other['text']) == token and
               (angled or abs(other.get('r', 0)) > .1) and
               abs(line['y']-other['y']) > 2*line['h'] for other in group)


def printed_footer(badge, source_lines, words, affines):
    """Keep contiguous English end matter intact on a same-language replacement.

    Only a detected frame anchors this protection. Keep the chapter slug and
    adjacent scheduling note as one row, plus an angled editorial strap at the
    outside corner. Never restore a strip across the width of a story panel.
    """
    h, w = badge.shape
    x, y, width, height = cv2.boundingRect(badge.astype(np.uint8))
    mask = badge.astype(np.uint8)
    right = x + width
    notes = []
    row_end = right
    for line in source_lines:
        a, b, u, v = (line[k] for k in ('x', 'y', 'w', 'h'))
        text = norm_text(line['text'])
        if y <= b + v/2 <= y + height and right - .15*height <= a <= right + 2.4*height:
            if re.fullmatch(r'(?:ch(?:apter)?\d+|.?end|breaknext\w+|nextweek)', text):
                row_end = max(row_end, round(a+u+.45*v))
        # Body speech is normally level, even next to the footer. Require
        # a sloping block of print in the corner, or a long single banner.
        angle = line.get('r', 0)
        if (a < .07*h and b > .82*h and u < .33*h and .012*h <= v <= .04*h
                and .07 < abs(angle) < .35 and len(text) >= 2):
            notes.append(line)
    if row_end > right:
        # Include the ellipsis, slash or pointer between OCR boxes.
        mask[y:min(h, y+height+3), right-1:min(w, row_end)] = 1
    for line in notes:
        a, b, u, v = (line[k] for k in ('x', 'y', 'w', 'h'))
        if u < .15*h and not any(
                other is not line and .55*v < abs(other['y']-b) < 1.8*v
                and abs(other['x']-a) < 2*v
                and abs(other.get('r', 0)-line['r']) < .08 for other in notes):
            continue
        rect = ((a+u/2, b+v/2), (u+v, 1.95*v), np.degrees(line['r']))
        cv2.fillConvexPoly(mask, np.rint(cv2.boxPoints(rect)).astype(np.int32), 1)
        # OCR sometimes misses the first line of a stacked caption.
        # Extend upward only in the absence of a neighbouring story line.
        if not any(b-2*v < z['y'] < b-.5*v and z['x'] < a+u+v
                   and z not in notes for z in source_lines):
            mask[max(0, round(b-1.6*v)):round(b+v/2),
                 max(0, round(a-v)):round(a+u+v)] = 1

    # A small angled sound label may touch the printed frame. Keep the
    # underlying original effect whole in that case. Dialogue always vetoes
    # restoration. Check every donor again after expanding the protected area.
    labels, dialogue = [], []
    for group, affine in zip(words, affines):
        for line, rect in zip(group, word_boxes_small(group, affine)):
            (cx, cy), (u, v), angle = rect
            if cy + max(u, v) < .79*h:
                continue
            text = line['text'].strip()
            if footer_effect(line, group):
                labels.append((text, rect))
            else:
                # A second OCR tile may contain only the tail of a sound.
                if len(norm_text(text)) == 1 and any(
                        other['text'].endswith(text) and footer_effect(other, group)
                        and other['x'] <= line['x'] < other['x'] + other['w']
                        and abs(line['y']-other['y']) < other['h'] for other in group):
                    continue
                a, b, dx, dy = cv2.boundingRect(cv2.boxPoints(rect))
                dialogue.append((a+dx/2, b+dy/2, dx, dy, text))
    retained = []
    for text, (center, (u, v), angle) in labels:
        pad = min(u, v)
        polygon = cv2.boxPoints((center, (u+pad, v+pad), angle)).round().astype(np.int32)
        a, b, dx, dy = cv2.boundingRect(polygon)
        if mask[max(b, 0):max(b+dy, 0), max(a, 0):max(a+dx, 0)].any():
            cv2.fillConvexPoly(mask, polygon, 1)
            retained.append(text)
        else:
            dialogue.append((*center, dx, dy, text))
    protected = mask > 0
    return protected, badge_overlaps_text(protected, dialogue), sorted(set(retained)), dialogue


def footer_context(source, composite, printed, dialogue, source_lines):
    """Protect the original screen around the footer, including disconnected dots.

    Keep a buffer around BOTH editions' lettering. A shorter replacement can
    leave part of the old line outside the new box. Context outside the printed
    matter itself still goes through the residue check.
    """
    h, w = printed.shape
    top = round(.68*h)
    core = printed[top:]
    blocked = np.zeros_like(core, np.uint8)
    boxes = list(dialogue)
    for line in source_lines:
        x, y, u, v = (line[k] for k in ('x', 'y', 'w', 'h'))
        if y+v >= top and not badge_contains(printed, line):
            boxes.append((x+u/2, y+v/2, u, v, line['text']))
    for cx, cy, u, v, _ in boxes:
        pad = max(8, round(min(u, v)*.8))
        x0, x1 = max(0, int(cx-u/2)-pad), max(0, int(cx+u/2)+pad)
        y0, y1 = max(0, int(cy-v/2)-top-pad), max(0, int(cy+v/2)-top+pad)
        blocked[y0:y1, x0:x1] = 1

    distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
    delta = cv2.absdiff(source[top:], composite[top:]).max(axis=2)
    changed = cv2.dilate((delta > 18).astype(np.uint8), np.ones((5, 5), np.uint8))
    n, labels = cv2.connectedComponents(changed)
    # Prefer whole patches. Do not follow a connected edit into a balloon.
    allowed = np.zeros(n, bool)
    allowed[labels[core]] = True
    allowed[0] = False
    allowed[labels[0]] = False
    allowed[labels[(blocked > 0) | (distance > .16*h)]] = False
    # An edited patch can run from the caption into a translated balloon.
    # Restore the native printing in its vicinity away from either set of
    # glyphs, including the area behind the donor's continuation plate.
    gray = cv2.cvtColor(source[top:], cv2.COLOR_BGR2GRAY)
    detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1))
    size = 2*round(.007*h)+1
    grain = cv2.blur(detail, (size, size)) > 20
    textured = cv2.dilate(grain.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    nearby = (distance < .115*h) & textured
    nearby[round(.92*h)-top:] |= distance[round(.92*h)-top:] < .16*h
    keep = printed.copy()
    keep[top:] |= allowed[labels] | (nearby & (blocked == 0))
    return keep


def badge_contains(mask, line):
    if mask is None:
        return False
    x, y, w, h = (int(line[k]) for k in ('x', 'y', 'w', 'h'))
    area = mask[max(0,y):max(0,y+h), max(0,x):max(0,x+w)]
    return bool(area.size and area.mean() >= .8)


def badge_overlaps_text(mask, boxes):
    """Reject a footer that would cover lettering. Clip boxes at spread boundaries."""
    for cx, cy, w, h, text in boxes:
        x0, x1 = max(0, int(cx - w/2)), max(0, int(cx + w/2))
        y0, y1 = max(0, int(cy - h/2)), max(0, int(cy + h/2))
        area = mask[y0:y1, x0:x1]
        if area.size and area.mean() > .05 and text.strip():
            return True
    return False


def without_end_plate(lines, pattern):
    """Remove a recognized end plate and clipped OCR repeats within that same line."""
    plates = [line for line in lines if pattern.search(line["text"])]
    def part_of_plate(word):
        token = norm_text(word["text"])
        if not token:
            return False
        x, y, w, h = (word[k] for k in ("x", "y", "w", "h"))
        for plate in plates:
            if token not in norm_text(plate["text"]):
                continue
            a, b, u, v = (plate[k] for k in ("x", "y", "w", "h"))
            dx = min(x+w, a+u) - max(x, a)
            dy = min(y+h, b+v) - max(y, b)
            if dx > .9*w and dy > .8*h and abs(y+h/2-b-v/2) < .3*v:
                return True
        return False
    return [line for line in lines if line not in plates and not part_of_plate(line)]


def end_plate(en, segs, rx=END_PLATE):
    """EN-px rects of the end-of-chapter plate ("To be continued!") on an English last page.

    MANGA Plus adds it to the English page only; where it sits and how it looks varies by series,
    so it is found by its text: the Lens line plus the dark plate behind it. With rx=SRC_END, the
    source edition's own end plate ("CONTINUA...") on its page.
    """
    g = cv2.cvtColor(en, cv2.COLOR_BGR2GRAY)
    _, lab, stats, _ = cv2.connectedComponentsWithStats((g < 70).astype(np.uint8))
    out = []
    for sg in segs:
        if not rx.search(sg["text"]):
            continue
        x, y, w, h = (int(round(sg[k])) for k in ("x", "y", "w", "h"))
        th_ = max(h, 8)
        x0, y0 = max(0, x - 2 * th_), max(0, y - th_)
        x1, y1 = min(g.shape[1], x + w + 2 * th_), min(g.shape[0], y + h + th_)
        ids = np.unique(lab[y:y + h, x:x + w])
        ids = ids[ids > 0]
        # A bevelled plate can extend beyond the OCR line by more than two
        # line heights. Follow the whole dark component only if it is compact,
        # so a touching panel border cannot exclude the surrounding artwork.
        for left, top, width, height, area in stats[ids]:
            if w <= width <= w + 10 * th_ and height <= 4 * th_ and area > 0.4 * width * height:
                x0, x1 = min(x0, left), max(x1, left + width)
                y0, y1 = min(y0, top), max(y1, top + height)
        reg = np.isin(lab[y0:y1, x0:x1], ids)
        bx0, by0, bx1, by1 = x, y, x + w, y + h
        if reg.any():
            ys, xs = np.nonzero(reg)
            bx0, by0 = min(bx0, x0 + xs.min()), min(by0, y0 + ys.min())
            bx1, by1 = max(bx1, x0 + xs.max() + 1), max(by1, y0 + ys.max() + 1)
        pad = max(4, th_ // 3)  # the plate's white rim
        out.append((bx0 - pad, by0 - pad, bx1 - bx0 + 2 * pad, by1 - by0 + 2 * pad))
    return out


def _donor_text(crops):
    """Lens lines (any script) on each donor crop, as lists of (x, y, w, h, r) boxes in crop px,
    or None when Lens cannot run."""
    import tempfile
    if os.environ.get("MT_NO_DONOR_OCR"):
        return None
    with tempfile.TemporaryDirectory(prefix="mt_endocr_") as td:
        paths = []
        for j, c in enumerate(crops):
            pth = str(Path(td) / f"{j}.png")
            cv2.imwrite(pth, c)
            paths.append(pth)
        found = EnglishWords(paths, scale=2, script=re.compile(r"[^\W\d_]")).result()
    if not found:
        return None
    # a line of four letters or more: an end line or a credit, not a misread of the art; a short
    # end word ("FIN", "FIM") is kept too, since no plate may take another edition's end word
    return [[(w["x"], w["y"], w["w"], w["h"], w.get("r", 0)) for w in found.get(pth, [])
             if len(re.sub(r"[\W\d_]", "", w["text"])) >= 4 or PLATE_END.search(w["text"])]
            for pth in paths]


def _fill_plate(res, tg, box, ok, ring, wsl, feather=4):
    """One end plate (box, source px) filled from aligned donors [(d, v)]. Returns per-donor
    (lettering, ring error) and the order used, for diagnostics."""
    x0, y0, x1, y1 = box
    wy0, wx0 = wsl[0].start, wsl[1].start
    B = lambda a, s_: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s_)
    tw = tg[wsl]
    rw = ring[wsl]
    pl = np.zeros(tw.shape, bool)
    pl[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = True
    prints = [d[wsl] for d, _ in ok]
    vs = [v[wsl] for _, v in ok]
    # Fit the curve on shared art in the ring so nearby translated text cannot wash out
    # the donor's dots (the German screen beneath the Portuguese plate on OP 1199 p11).
    tb = B(tw, 2)
    toned = [donor_tone(d, tw, rw & v & (np.abs(B(d, 2) - tb) < 35))
             for d, v in zip(prints, vs)]
    # lettering: a dense patch of the plate where a donor differs from most other donors (its
    # own end line, "CONTINUARÁ", "À suivre.", with the white outline round it); a lighter or
    # bolder scan of the same art differs only in thin traces along its lines
    bl = [B(t, 1.5) for t in toned]
    let, own = [], []
    for j, v in enumerate(vs):
        oth = [i for i in range(len(ok)) if i != j]
        if not oth:
            let.append(0.0)
            own.append(np.zeros(tw.shape, bool))
            continue
        cnt = sum(((np.abs(bl[j] - bl[i]) > 60) & vs[i]).astype(np.float32) for i in oth)
        cov = sum(vs[i].astype(np.float32) for i in oth)
        odd = ((2 * cnt > cov) & v).astype(np.float32)
        dens = cv2.boxFilter(odd, -1, (31, 31))
        let.append(float(dens[pl].max()) if pl.any() else 0.0)
        own.append(cv2.dilate((dens > 0.2).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    # Lens settles it where it can run: a donor whose crop has a line of text on the plate is
    # lettered there, whatever the pixels say (most donors may carry an end line)
    txt = _donor_text([np.ascontiguousarray(d[wsl]) for d, _ in ok]) if ok else None
    if txt is not None:
        let, own = [], []
        for j, bxs in enumerate(txt):
            m = np.zeros(tw.shape, np.uint8)
            for bx, by, bw, bh, r in bxs:
                cv2.fillPoly(m, [cv2.boxPoints(((bx + bw / 2, by + bh / 2), (bw + 12, bh + 12),
                                                float(np.degrees(r)))).astype(np.int32)], 1)
            own.append(m > 0)
            let.append(1.0 if (own[-1] & pl).any() else 0.0)
    # A short end word ("FIN" on a Sakamoto Days plate) is under Lens' line length, and where the
    # source plate is drawn over blank paper the difference from most other donors marks every
    # donor at once: the ink one donor prints that no other does, measured against the others'
    # median, which a print that is merely darker does not match (the German screen on OP 1199 p11)
    if len(ok) > 1:
        stk = np.stack(bl)
        for j, v in enumerate(vs):
            med = np.median(np.delete(stk, j, axis=0), axis=0)
            dens = cv2.boxFilter(((bl[j] < 128) & (med > bl[j] + 60) & v).astype(np.float32), -1, (31, 31))
            let[j] = max(let[j], float(dens[pl].max()) if pl.any() else 0.0)
            own[j] |= cv2.dilate((dens > 0.2).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # among the clean ones, the print most like the source's round the plate (2 px tone; the
    # worst tenth left out, so a donor's own lettering in the ring does not count)
    def terr(t, v):
        m = rw & v
        if m.sum() < 1000:
            return 1e9
        e = np.abs(B(t, 2) - B(tw, 2))[m]
        return float(e[e <= np.percentile(e, 90)].mean())
    rerr = [terr(t, v) for t, v in zip(toned, vs)]
    clean = [l_ < 0.25 for l_ in let]
    order = sorted(range(len(ok)), key=lambda j: (not clean[j], rerr[j]))
    # The best donor's own lettering goes in only while some donor is unlettered: when every
    # donor prints something on the plate, none of it is pasted and the hole is rebuilt from the
    # print round it (Sakamoto 284 p21: the soft Spanish edition drops out of the full run and the
    # French "FIN" would otherwise sit on white paper). Only the ink those lines print is kept
    # out then: a Lens line box also spans the blank paper between words, and a hole that wide
    # lets the print above the plate be mirrored into it (that page's panel edge came down as a
    # dash)
    bare = not any(clean)
    if bare:
        own = [o & (cv2.dilate((t < 160).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0)
               for o, t in zip(own, toned)]
    # filled over the plate and a feather band round it
    ex = cv2.dilate(pl.astype(np.uint8), np.ones((2 * feather + 1, 2 * feather + 1), np.uint8)) > 0
    val = np.zeros(tw.shape, np.float32)
    todo = ex.copy()
    # the best donor first; where it does not reach (the page edge), the next ones, never on
    # their own lettering
    for j in order:
        put = todo & vs[j] & (~own[j] if (j != order[0] or bare) else True)
        val[put] = toned[j][put]
        todo &= ~put
    # the valid areas are eroded 9x9, which leaves a strip along the page edge that every donor
    # does print: there their pixels up to the scan's own edge (less its 1 px resampling ramp)
    for j in order:
        if not todo.any():
            break
        full = cv2.erode(cv2.dilate(vs[j].astype(np.uint8), np.ones((9, 9), np.uint8)), np.ones((3, 3), np.uint8)) > 0
        put = todo & full & (~own[j] if (j != order[0] or bare) else True)
        val[put] = toned[j][put]
        todo &= ~put
    if todo.any():  # the last px no scan reaches: the art beside it mirrored (a copy of the
        # nearest pixel smears a line that meets the edge into a wedge)
        filled = ex & ~todo  # outside the band nothing was filled (val is 0 there)
        _, lab = cv2.distanceTransformWithLabels((~filled).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(filled)
        lut = np.zeros(lab.max() + 1, np.int64)
        lut[lab[zy, zx]] = np.arange(len(zy))
        ty, tx = np.nonzero(todo)
        k = lut[lab[ty, tx]]
        ny, nx = zy[k], zx[k]
        my, mx = np.clip(2 * ny - ty, 0, tw.shape[0] - 1), np.clip(2 * nx - tx, 0, tw.shape[1] - 1)
        good = ~todo[my, mx] & ex[my, mx]
        if bare:
            # a hole left under every donor's lettering: continue the print only where the
            # mirrored side matches the nearest side, else take the nearest alone (the panel
            # edge above Sakamoto 284 p21's plate would be mirrored down into the hole as a dash)
            good &= np.abs(val[my, mx] - val[ny, nx]) < 48
        val[ty, tx] = np.where(good, val[my, mx], val[ny, nx])
    # one tone curve for the whole window cannot match a halftone whose dots print smaller or
    # bigger in places (OP 1199: the Thai screen under the plate came out 23 levels lighter than
    # the source's beside it): the donor's ink scaled to the source's, measured on a band just
    # outside the plate (4 px blur, over a screen's period) and spread inward
    j0 = order[0] if order else None
    if j0 is not None:
        cur = res[wsl] if res.ndim == 2 else cv2.cvtColor(res[wsl], cv2.COLOR_BGR2GRAY)
        ink_s, ink_d = B(255.0 - cur, 4), B(255.0 - toned[j0], 4)
        disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        band = (cv2.dilate(pl.astype(np.uint8), disk(24)) > 0) & ~(cv2.dilate(pl.astype(np.uint8), disk(feather + 2)) > 0)
        gr = ink_s / np.maximum(ink_d, 1.0)
        # Measure shared tone away from mismatched strokes (the book's edge on OP 1199 p11).
        samp = (band & vs[j0] & (ink_s > 12) & (ink_d > 12) & (np.abs(ink_s - ink_d) < 20)).astype(np.float32)
        if samp.sum() > 200:
            # local (a screen's dots can print lighter beside the plate's top and heavier beside
            # its foot), and inside the plate the nearest measured gain
            num, den = B(gr * samp, 10), B(samp, 10)
            have = den > 0.1 * float(den.max())
            gain = np.where(have, num / np.maximum(den, 1e-6), 1.0).astype(np.float32)
            _, lab = cv2.distanceTransformWithLabels((~have).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            hy, hx = np.nonzero(have)
            lut = np.zeros(lab.max() + 1, np.int64)
            lut[lab[hy, hx]] = np.arange(len(hy))
            gain = B(gain[hy, hx][lut[lab]], 8)
            val = np.where(ex, 255.0 - np.clip((255.0 - val) * gain, 0, 255), val)
    # weight 1 on the plate, fading to 0 across the band outside it
    dist = cv2.distanceTransform((~pl).astype(np.uint8), cv2.DIST_L2, 5)
    a = np.clip(1 - dist / (feather + 1), 0, 1)[..., None] if res.ndim == 3 else np.clip(1 - dist / (feather + 1), 0, 1)
    win = res[wsl].astype(np.float32)
    vv = val[..., None] if res.ndim == 3 else val
    res[wsl] = np.where((ex[..., None] if res.ndim == 3 else ex), a * vv + (1 - a) * win, win).clip(0, 255).astype(res.dtype)
    return let, rerr, order


def plaque_ink(page, line):
    """Isolate light type enclosed by continuous black paper on all sides."""
    x, y, w, h = (int(round(line[k])) for k in ("x", "y", "w", "h"))
    if min(w, h) <= 0:
        return None
    pad = max(4, round(h*.30))
    x0, y0 = max(0,x-pad), max(0,y-pad)
    x1, y1 = min(page.shape[1], x+w+pad), min(len(page), y+h+pad)
    if x0 >= x1 or y0 >= y1:
        return None
    patch = cv2.cvtColor(page[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    rows = np.flatnonzero(np.max(patch, axis=1) < 55)
    cols = np.flatnonzero(np.max(patch, axis=0) < 55)
    if not len(rows) or not len(cols):
        return None
    a,b = int(cols[0]),int(cols[-1])+1
    c,d = int(rows[0]),int(rows[-1])+1
    if b-a < w or d-c < h:
        return None
    ink = patch[c:d,a:b]
    if not .07 < (ink > 155).mean() < .65:
        return None
    return (x0+a, y0+c, x0+b, y0+d), ink


def english_footer(page, lines):
    for line in sorted(lines, key=lambda b: -b["w"]):
        if line["y"] > .82*len(page) and re.fullmatch(r"\s*to be continued[.!…\s]*", line["text"], re.I):
            found = plaque_ink(page, line)
            if found is not None:
                return found[1]


def fill_portuguese_end(res, source, segs, english, valid, footer_print=None):
    """Use aligned art only when the English end strip is elsewhere.

    Excluded English plates are invalid in the alignment mask. A partial
    splice would leave half a plaque, so let verification fall back instead.
    """
    height, width = valid.shape
    pattern = re.compile(r"^\s*(?:continua|fim)[.!…\s]*$", re.I)
    footer = [s for s in segs if s["y"] > .82 * height and pattern.match(s["text"])]
    if not footer:
        return []
    boxes = []
    if footer_print is not None and all(b["text"].strip().lower().startswith("continua") for b in footer):
        for line in footer:
            found = plaque_ink(source, line)
            if found is None:
                return None
            (x0,y0,x1,y1), patch = found
            scale = min((x1-x0)/footer_print.shape[1], (y1-y0)/footer_print.shape[0])
            letters = cv2.resize(footer_print, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            dy, dx = (np.array(patch.shape) - letters.shape)//2
            patch[:] = 0
            patch[dy:dy+len(letters), dx:dx+letters.shape[1]] = letters
            boxes.append(((x0,y0,x1,y1), patch))
        # Undo any ordinary text removal inside the plaque before replacing
        # only its typeset interior. Its bevel and the surrounding art stay put.
        for x, y, w, h in end_plate(source, footer, pattern):
            sl = np.s_[max(0,y):y+h, max(0,x):x+w]
            res[sl] = source[sl]
        for (x0,y0,x1,y1), patch in boxes:
            res[y0:y1,x0:x1] = patch[...,None]
        return [box for box,_ in boxes]
    for x, y, w, h in end_plate(source, footer, pattern):
        x0, x1 = max(0, x), min(width, x+w)
        y0, y1 = max(0, y), min(height, y+h)
        sl = np.s_[y0:y1, x0:x1]
        if x1 <= x0 or y1 <= y0:
            return None
        # Trim mismatch can leave a few missing columns at a physical page
        # edge. Only extend blank paper, never art or a gap inside the page.
        patch = english[sl]
        if not valid[sl].all():
            margin = max(2, round(.004 * width))
            if x0 == 0 and valid[y0:y1, margin:x1].all() and x1 > margin+5:
                edge = english[y0:y1, margin:margin+5]
                left, right = 0, margin
            elif x1 == width and valid[y0:y1, x0:width-margin].all() and x0 < width-margin-5:
                edge = english[y0:y1, width-margin-5:width-margin]
                left, right = width-margin, width
            else:
                return None
            if edge.min() < 245:
                return None
            patch = patch.copy()
            patch[:, left-x0:right-x0] = np.median(edge)
        if (patch < 70).mean() > .45:
            return None
        boxes.append(((x0, y0, x1, y1), patch))
    for (x0, y0, x1, y1), patch in boxes:
        res[y0:y1, x0:x1] = patch
    return [box for box, _ in boxes]


def clear_paper_footer(res, source, lines):
    """Remove a complete end notice only in an isolated, unprinted bottom margin."""
    height, width = source.shape[:2]
    boxes = []
    for line in lines:
        if not re.fullmatch(r"\s*(?:[àa]\s+suivre|continuará|continua|bersambung)[.!…\s]*",
                            line["text"], re.I):
            continue
        x, y, w, h = (round(line[key]) for key in ("x", "y", "w", "h"))
        if (y < .93*height or not .008*height <= h <= .035*height or
                not 2*h < w < .4*width or abs(line.get("r", 0)) > .06):
            continue
        pad = max(8, round(.3*h))
        box = x-pad, y-pad, x+w+pad, y+h+pad
        a, b, u, v = box
        if a < 0 or b < 0 or u > width or v > height:
            continue
        margin = source[b:v, a:u]
        ring = np.ones(margin.shape[:2], bool)
        edge = pad//2
        ring[edge:-edge, edge:-edge] = False
        if margin[ring].min() < 238 or np.median(margin[ring]) < 253:
            continue
        if not .015 < (margin < 128).mean() < .3:
            continue
        if not any(abs(a-x0) < edge and abs(b-y0) < edge for x0, y0, _, _ in boxes):
            boxes.append(box)
    if len(boxes) != 1:
        return []
    a, b, u, v = boxes[0]
    res[b:v, a:u] = 255
    return boxes


def fill_src_end(res, src_g, segs, donors):
    """Replace the source edition's own end plate ("CONTINUA...") on the last page with another
    edition's art at that spot (owner, 2026-11-25: neither end strip, the Thai bottom instead).

    Editions print their end lines in different places (Thai prints none), so the donor used has
    no ink in the plate that the other donors lack, and of those the print most like the source's.
    Returns the filled rects (source px), which the leftover-line pass then leaves alone.
    """
    done = []
    if not segs or not donors:
        return done
    H, W = src_g.shape
    tg = src_g.astype(np.float32)
    if os.environ.get("MT_ENDDBG"):  # dev: the fill's inputs, to tune it offline
        np.savez_compressed(os.environ["MT_ENDDBG"] + ".npz", src=src_g, res=res,
                            rects=np.array(end_plate(cv2.cvtColor(src_g, cv2.COLOR_GRAY2BGR), segs, SRC_END)).reshape(-1, 4),
                            **{f"d{j}": d for j, (d, v) in enumerate(donors)}, **{f"v{j}": v for j, (d, v) in enumerate(donors)})
    for x, y, w, h in end_plate(cv2.cvtColor(src_g, cv2.COLOR_GRAY2BGR), segs, SRC_END):
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        sl = np.s_[y0:y1, x0:x1]
        # tone curve and local alignment fitted on the art round the plate (the plate differs)
        ring = np.zeros((H, W), bool)
        g = max(h, 60)
        wy0, wy1, wx0, wx1 = max(0, y0 - g), min(H, y1 + g), max(0, x0 - g), min(W, x1 + g)
        ring[wy0:wy1, wx0:wx1] = True
        ring[sl] = False
        # a plate at the page edge: donors cover most of it (their valid area is eroded there)
        ok = []
        for d, v in donors:
            if v[sl].mean() < 0.7:
                continue
            # the page-wide warp drifts by a few px at the corners: a shift fitted on the ring
            try:
                wm = np.eye(2, 3, dtype=np.float32)
                ws = np.s_[wy0:wy1, wx0:wx1]
                _, wm = native.align(cv2.GaussianBlur(tg[ws], (0, 0), 2), cv2.GaussianBlur(d[ws].astype(np.float32), (0, 0), 2),
                                             wm, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6),
                                             (ring[ws] & v[ws]).astype(np.uint8), 5)
                if np.abs(wm[:, 2]).max() < 40:
                    # a pure shift is the same in crop and page coordinates
                    d = cv2.warpAffine(d, wm, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=0)
                    v = cv2.warpAffine(v.astype(np.uint8), wm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            except cv2.error:
                pass
            ok.append((d, v))
        if not ok:
            continue
        let, rerr, order = _fill_plate(res, tg, (x0, y0, x1, y1), ok, ring, np.s_[wy0:wy1, wx0:wx1])
        if os.environ.get("MT_ENDDBG"):
            print(f"end plate {x0},{y0} {x1}x{y1}: lettering {[round(v, 3) for v in let]} "
                  f"ring err {[round(v, 2) for v in rerr]} order {order}", flush=True)
        done.append((x0, y0, x1, y1))
    return done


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
ART_SAME = 0.85     # likeness of the same art in both editions (.98); other words there reach .51 at most


def same_drawing(source, english, box):
    """Whether both editions show the same thing in the box, up to a few pixels apart.

    Small letters drawn into the art (a name on a cap) are read as text, but no edition replaces them.
    """
    height, width = source.shape[:2]
    x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(width, int(box[2])), min(height, int(box[3]))
    if min(x1 - x0, y1 - y0) < 12:
        return False
    soft = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    near = soft(english[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6])
    own = soft(source[y0:y1, x0:x1])
    return bool(own.std() > 10 and cv2.minMaxLoc(cv2.matchTemplate(near, own, cv2.TM_CCOEFF_NORMED))[1] > ART_SAME)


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
    if float(d[v].mean()) < ART_MIN_FRAC:
        return True
    return bool((en_valid[y0:y1, x0:x1] > 0).all()) and same_drawing(img, en_all, (x0, y0, x1, y1))


def read_ahead(pages):
    """OCR finished pages already now. Whoever needs the lines later finds them in the cache."""
    EnglishWords(pages, scale=1).result()


def lens_residue(paths, latin=None, reads=None):
    """OCR pages with Google Lens; return {path: [boxes of lines that are still source text]}.

    Thai source: lines containing Thai. Latin-script source: `latin` maps each path to
    (source page Lens lines, normalized English page text) for `latin_leftover`.
    """
    paths = list(map(str, paths))
    script = re.compile(r"\S")
    data = EnglishWords(paths, scale=1, script=script).result() or {}
    # A single failed tile invalidates the whole page. Give incomplete
    # pages one more pass without re-reading successes or accepting gaps.
    missing = [p for p in paths if p not in data]
    if missing:
        print(f"lens: retrying {len(missing)} incomplete page(s)")
        data.update(EnglishWords(missing, scale=1, script=script).result() or {})
    if reads is not None:
        reads.update(data)
    if latin is not None:
        return {p: [s for s in segs if latin_leftover(s, *latin.get(p, ([], "")))] for p, segs in data.items()}
    return {p: [s for s in segs if THAI.search(s["text"])] for p, segs in data.items()}


TINY_BOX = 20  # px; a one-glyph box smaller than this on both sides is art, not lettering


def tiny_detection(seg, min_box=TINY_BOX):
    """One Thai character in a box under `min_box` px on both sides: Lens read an art shape as a glyph."""
    return len(THAI.findall(seg["text"])) == 1 and seg["w"] < min_box and seg["h"] < min_box


def source_effect_lines(lines, core, dialogue, english=()):
    """Record the rotated ink boxes of kept labels, excluding speech and keep margins."""
    labels = []
    height, width = core.shape
    # Lens frequently returns a short suffix as a second read of a longer
    # dialogue line (``SAMA...`` inside ``AKEMURA-SAMA...``). Such a suffix is
    # not an independent retained effect, even when the two boxes are slightly
    # offset by overlapping tiles.
    normalized = [(line, re.sub(r"[^A-Z]", "", norm_text(line["text"]).upper())) for line in lines]

    def suffix_of_other(line, token):
        if len(token) < 3:
            return False
        x, y, w, h = (float(line[key]) for key in ("x", "y", "w", "h"))
        cx, cy = x + w / 2, y + h / 2
        for other, other_token in normalized:
            if other is line or len(other_token) <= len(token) or not other_token.endswith(token):
                continue
            ox, oy, ow, oh = (float(other[key]) for key in ("x", "y", "w", "h"))
            if (abs(cx - (ox + ow / 2)) <= .6 * ow and
                    abs(cy - (oy + oh / 2)) <= .6 * oh and
                    .6 * oh < h < 1.6 * oh):
                return True
        return False

    for line in lines:
        token = norm_text(line["text"])
        if len(token) < 3 or token.upper() in _COMMON or _ordinary_print(line, height, ()):
            continue
        if suffix_of_other(line, re.sub(r"[^A-Z]", "", token.upper())):
            continue
        hyphenated = (abs(line.get("r", 0)) > .2 and
                      re.fullmatch(r"[A-Z]{2,}-[A-Z]{2,}[.!]*", line["text"]))
        # Mixed-case fragments over large Japanese brushwork are often
        # read in both editions. Require a co-located independent read.
        drawing = (len(token) == 3 and _kana_misread(line["text"]) and line["h"] > .035*height
                   and any(len(norm_text(t)) == 2 and token.startswith(norm_text(t))
                           and abs(x-line["x"]-line["w"]/2) < .25*line["w"]
                           and abs(y-line["y"]-line["h"]/2) < .3*line["h"]
                           and .65*line["h"] < h < 1.4*line["h"] for x,y,w,h,t in english))
        if not (drawing or hyphenated or _repeated_sfx(line["text"]) or len(re.findall(r"[^\W_]+", line["text"])) == 1):
            continue
        x, y, w, h = (float(line[key]) for key in ("x", "y", "w", "h"))
        if min(w, h) <= 0:
            continue
        cx, cy = x + w/2, y + h/2
        box = cv2.boxPoints(((cx, cy), (w, h), float(np.degrees(line.get("r", 0))))).astype(np.int32)
        x0, y0 = np.maximum(box.min(axis=0), 0)
        x1, y1 = np.minimum(box.max(axis=0) + 1, (width, height))
        if x1 <= x0 or y1 <= y0:
            continue
        mask = np.zeros((y1-y0, x1-x0), np.uint8)
        cv2.fillPoly(mask, [box - np.array([x0, y0], np.int32)], 1)
        inside = mask > 0
        sl = np.s_[y0:y1, x0:x1]
        if not inside.any() or not core[sl][inside].all():
            continue
        # A nearby caption's padded bounds can graze the outside edge.
        overlap = dialogue[sl] & inside
        if overlap.any():
            radius = max(1, round(.1 * min(w, h)))
            inner = cv2.erode(mask, np.ones((2*radius+1, 2*radius+1), np.uint8), borderValue=0)
            # A tall effect can touch a caption on its outer rim. Only
            # count the actual effect outside that caption as protected.
            tall = h > .65*w and h > .02*height
            if overlap.sum() > (.12 if tall else .035) * inside.sum() or inner[overlap].any():
                continue
            inside &= ~overlap
        labels.append((token, cx, cy, w, h, sl, inside))
    return labels


def printed_effect(hit, labels, source, output):
    """OCR can jitter. Require a local match and pixel identity throughout the effect."""
    read = norm_text(hit["text"])
    x, y, width, height = (hit[k] for k in ("x", "y", "w", "h"))
    for token, cx, cy, w, h, sl, inside in labels:
        # A tightly cropped tilted label can pick up punctuation from
        # the art. Require multiple local reads with identical source ink.
        if (token == read and len(read) >= 4 and inside.mean() < .8
                and abs(x+width/2-cx) < .18*w and abs(y+height/2-cy) < .3*h
                and .72*w <= width <= 1.25*w and .6*h <= height <= 1.3*h):
            nearby = [(r,m) for name,a,b,_,_,r,m in labels
                      if name == token and abs(a-cx) < .1*w and abs(b-cy) < .15*h]
            if len(nearby) >= 2 and all(np.array_equal(source[r][m], output[r][m]) for r,m in nearby):
                return True
        # A second tile can misread the first letter of a repeated
        # display word. Require independent matching source boxes here,
        # another occurrence elsewhere, and unchanged print throughout.
        if (len(token) >= 5 and len(read) == len(token) and token[1:] == read[1:]
                and h > .022*len(source) and abs(x+width/2-cx) < .12*w
                and abs(y+height/2-cy) < .18*h and abs(width-w) < .25*w
                and abs(height-h) < .3*h):
            copies = [(a,b,region,ink) for name,a,b,_,_,region,ink in labels if name == token]
            local = [(region,ink) for a,b,region,ink in copies if abs(a-cx)<.1*w and abs(b-cy)<.15*h]
            if (len(local) >= 2 and any(np.hypot(a-cx,b-cy)>w for a,b,_,_ in copies)
                    and all(np.array_equal(source[r][m], output[r][m]) for r,m in local)):
                return True
            # A tall redraw may occur only once. Two different source
            # footprints must agree, including the entire final OCR box.
            if (h > .75*w and len({(r[0].start, r[1].start) for r,_ in local}) >= 2
                    and abs(width-w) < .1*w and abs(height-h) < .1*h
                    and abs(x+width/2-cx) < .05*w and abs(y+height/2-cy) < .06*h):
                area = np.s_[max(0,int(y)):int(y+height), max(0,int(x)):int(x+width)]
                if (source[area].size and np.array_equal(source[area], output[area])
                        and all(np.array_equal(source[r][m], output[r][m]) for r,m in local)):
                    return True
        # A tile may read one half of a repeated effect, or join a
        # single adjacent brush stroke to an oversized display word.
        half = (len(read) >= 3 and token == read*2 and .32*w <= width <= .64*w
                and .48*h <= height <= 1.2*h and .12*w <= abs(x+width/2-cx) <= .38*w
                and abs(y+height/2-cy) < .56*h)
        joined = (len(token) >= 4 and h >= .05*len(source) and w > .1*len(source)
                  and re.fullmatch("[A-Z]+", hit["text"]) and read[1:] == token
                  and 1.15*w < width < 1.75*w and abs(x+width-cx-w/2) < .08*w
                  and abs(y-cy+h/2) < .15*h and abs(height-h) < .18*h)
        if half or joined:
            area = np.s_[max(0,int(y)):int(y+height), max(0,int(x)):int(x+width)]
            if (source[area].size and np.array_equal(source[area], output[area])
                    and np.array_equal(source[sl][inside], output[sl][inside])):
                return True
        # A tilted hyphenated effect can be split at the hyphen, with
        # the suffix read on the perpendicular axis. Require an intact
        # classified effect and a read wholly local to its printed footprint.
        if (hit["text"].startswith("-") and 4 <= len(read) < len(token)
                and token.endswith(read) and len(read) >= .55*len(token)
                and abs(width-h) <= .15*h and .5*w <= height <= w
                and abs(x+width/2-cx) <= .25*w and abs(y+height/2-cy) <= .25*h):
            area = np.s_[max(0, int(y)):max(0, int(y+height)),
                         max(0, int(x)):max(0, int(x+width))]
            if (source[area].size and np.array_equal(source[area], output[area])
                    and np.array_equal(source[sl][inside], output[sl][inside])):
                return True
        # A leading OCR hash may be the adjacent Japanese stroke. Require
        # full pixel identity of both the expanded read and the source glyphs.
        if (hit["text"].startswith("#") and read == token and len(token) >= 3
                and w <= width <= 1.7*w and h <= height <= 2.1*h
                and abs(x+width-cx-w/2) <= .18*w and abs(y-cy+h/2) < .35*h):
            area = np.s_[max(0,int(y)):int(y+height), max(0,int(x)):int(x+width)]
            if source[area].size and np.array_equal(source[area], output[area]) and np.array_equal(
                    source[sl][inside], output[sl][inside]):
                return True
        # OCR sometimes rotates the same steep three-letter read by
        # a quarter turn. Its centre and full printed footprint must agree.
        if (token == read and abs(x+width/2-cx) < .12*w and abs(y+height/2-cy) < .12*h
                and abs(width-h) < .2*h and abs(height-w) < .2*w
                and np.array_equal(source[sl][inside], output[sl][inside])):
            return True
        if abs(y + height/2 - cy) > .17*h or abs(height-h) > .25*h:
            continue
        # Two apparent digits can be one cropped brushstroke. Require a
        # single connected contour spanning the prefix, an independent
        # instance of the sound and the same intact expanded read as below.
        brush = False
        if (len(token) >= 5 and token.isalpha() and re.fullmatch(rf"\d\d{token}", read)
                and h > .03*len(source) and 1.2*w < width <= 1.45*w and x >= 0 and y >= 0
                and any(name == token and np.hypot(a-cx, b-cy) > w for name,a,b,*_ in labels)):
            prefix = source[int(y):int(y+height), int(x):round(cx-w/2)]
            if prefix.size and prefix.shape[1] >= .2*w:
                ink = cv2.cvtColor(prefix, cv2.COLOR_BGR2GRAY) if prefix.ndim == 3 else prefix
                stats = cv2.connectedComponentsWithStats((ink < 140).astype(np.uint8))[2][1:]
                brush = any(a == b == 0 and c == ink.shape[1] and d == ink.shape[0]
                            and .06 < count/ink.size < .4 for a,b,c,d,count in stats)
                if not brush:
                    # A cropped outline can look like several pen strokes
                    # when the connecting corner lies just outside the tile.
                    # Require a single component in the full print crossing
                    # all four crop edges and identical pixels on that path.
                    pad = max(2,round(.09*h))
                    left,top = max(0,int(x)-pad),max(0,int(y)-pad)
                    region = np.s_[top:int(y+height)+pad,left:round(cx-w/2)+pad]
                    expanded = source[region]
                    plane = cv2.cvtColor(expanded,cv2.COLOR_BGR2GRAY) if expanded.ndim==3 else expanded
                    _,components = cv2.connectedComponents((plane<140).astype(np.uint8))
                    dy,dx = int(y)-top,int(x)-left
                    crop = components[dy:dy+ink.shape[0],dx:dx+ink.shape[1]]
                    spanning = set(crop[0]) & set(crop[-1]) & set(crop[:,0]) & set(crop[:,-1])
                    for idx in spanning - {0}:
                        path = components == idx
                        fraction = (crop==idx).mean()
                        if (.06<fraction<.4 and path.sum()>(crop==idx).sum()
                                and np.array_equal(expanded[path],output[region][path])):
                            brush = True
                            break
        if brush or (len(token) >= 4 and token.isalpha() and re.fullmatch(rf"(?:\d{token}|{token}\d)", read)):
            # An adjacent drawn stroke can be read as a digit. Require
            # the opposite edge to line up and the *entire* read to be intact.
            edge = x + width - cx - w/2 if read[0].isdigit() else x - cx + w/2
            area = np.s_[max(0, int(y)):int(y+height), max(0, int(x)):int(x+width)]
            if (not w <= width <= 1.45*w or abs(edge) > .1*w or not source[area].size
                    or not np.array_equal(source[area], output[area])):
                continue
        else:
            # A repeated sound may lose its last letter before an ellipsis.
            truncated = (len(token) >= 8 and token == token[:len(token)//2] * 2
                         and read == token[:-1] and hit["text"].endswith("..."))
            # A tilted display word may get one interior letter misread.
            # Insist on the same footprint, endpoints and exact source pixels.
            jitter = (len(token) >= 5 and len(token) == len(read) and token.isalpha() and read.isalpha()
                      and token[0] == read[0] and token[-1] == read[-1]
                      and sum(a != b for a, b in zip(token, read)) == 1
                      and inside.mean() < .85 and abs(x + width/2 - cx) < .05*w
                      and abs(y + height/2 - cy) < .05*h and abs(width-w) < .1*w and abs(height-h) < .1*h)
            if ((token != read and not truncated and not jitter) or abs(x + width/2 - cx) > .17*w or abs(width-w) > .25*w):
                continue
        if np.array_equal(source[sl][inside], output[sl][inside]):
            return True
    return False


def retained_reads(hits, labels, source, output):
    """Match an effect once across OCR tiles that disagree on its orientation.

    One read must pass the full label check. Another tile may draw a
    narrower box around the same letters, but it must have the same text
    and centre, with identical pixels throughout its own box. Never chain
    matches through other partial reads.
    """
    exact = [hit for hit in hits if printed_effect(hit, labels, source, output)]
    matched = {id(hit) for hit in exact}
    for hit in hits:
        if id(hit) in matched:
            continue
        x, y, w, h = (hit[k] for k in ("x", "y", "w", "h"))
        # A single OCR tile can fuse the pair and confuse the last
        # letters. Require exact, independently verified reads at BOTH
        # ends of the oversized display and an intact source group.
        token = norm_text(hit["text"])
        if (h > .025*len(source) and w > 3*h and len(token) >= 6
                and token == token[:len(token)//2]*2):
            parts = [a for a in exact if .28*w < a["w"] < .6*w
                     and abs(a["y"]+a["h"]/2-y-h/2) < .3*h and .6*h < a["h"] < 1.4*h]
            left = [norm_text(a["text"]) for a in parts if abs(a["x"]-x) < .1*w]
            right = [norm_text(a["text"]) for a in parts if abs(a["x"]+a["w"]-x-w) < .1*w]
            if (token[:len(token)//2] in left+right and
                    any(len(a+b) == len(token) and sum(u != v for u,v in zip(a+b, token)) <= 1
                        for a in left for b in right) and
                    any(len(name) == len(token) and abs(cx-x-w/2) < .07*w and abs(cy-y-h/2) < .2*h
                        and abs(width-w) < .1*w and abs(height-h) < .25*h
                        and np.array_equal(source[sl][inside], output[sl][inside])
                        for name,cx,cy,width,height,sl,inside in labels)):
                matched.add(id(hit))
                continue
        # A misread letter in a label whose own pixels, and the whole box around
        # it, still equal the source is that same retained label.
        if len(token) >= 5 and any(
                abs(len(name) - len(token)) <= 1
                and difflib.SequenceMatcher(None, name, token, autojunk=False).ratio() >= .8
                and abs(cx-x-w/2) < .15*w and abs(cy-y-h/2) < .2*h
                and .6 < width/max(1, w) < 1.6 and .6 < height/max(1, h) < 1.6
                and np.array_equal(source[sl][inside], output[sl][inside])
                for name, cx, cy, width, height, sl, inside in labels):
            box = np.s_[max(0, int(y)):max(0, int(y+h)), max(0, int(x)):max(0, int(x+w))]
            if np.array_equal(source[box], output[box]):
                matched.add(id(hit))
                continue
        for other in exact:
            if norm_text(hit["text"]) != norm_text(other["text"]):
                continue
            u, v, a, b = (other[k] for k in ("x", "y", "w", "h"))
            # A tighter reread may omit the top or bottom of slanted
            # ink. Accept only a contained copy of the exact same token,
            # with no changed pixel anywhere in the larger rectangle.
            contained = (len(token) >= 4 and u <= x and v <= y and x+w <= u+a and y+h <= v+b
                         and w >= .8*a and h >= .65*b and w*h >= .55*a*b
                         and np.array_equal(source[int(v):int(v+b),int(u):int(u+a)],
                                            output[int(v):int(v+b),int(u):int(u+a)]))
            if not contained and (abs(x+w/2-u-a/2) > .1*min(w, a) or abs(y+h/2-v-b/2) > .1*min(h, b)
                                  or not .55*a*b <= w*h <= 1.45*a*b):
                continue
            sl = np.s_[max(0, int(y)):max(0, int(y+h)), max(0, int(x)):max(0, int(x+w))]
            if source[sl].size and np.array_equal(source[sl], output[sl]):
                matched.add(id(hit))
                break
    return matched


def uncertain_small_print(page, height, *, strict=False):
    """Flag unreadable small print. In strict mode also check dense document lettering."""
    skipped = {tuple(line['box']) for line in page.get('lines', [])
               if line.get('skipped') == 'no isolated dark type'}
    if strict:
        # In a document, OCR may recover some of the words despite visibly
        # merged strokes. Require three distinct unmeasurable labels at
        # under 12.6 px per character on a 2100 px page and one disagreement.
        tiny = set()
        for line in page.get('lines', []):
            box = tuple(line['box'])
            text = norm_text(line['text'])
            if box in skipped and len(text) >= 4 and box[2]-box[0] < .006 * height * len(text):
                tiny.add(text)
        if len(tiny) >= 3 and any(tuple(line['box']) in skipped and norm_text(line['text']) in tiny
                                  for line in page.get('ocr_disagreements', [])):
            return True
    tokens, centers = set(), []
    for line in page.get('ocr_disagreements', []):
        text = norm_text(line['text'])
        if len(text) < 4 or text in tokens or tuple(line['box']) not in skipped:
            continue
        x, y, right, bottom = line['box']
        if right - x > .008 * height * len(text):
            continue
        center = ((x + right) / 2, (y + bottom) / 2)
        # Overlapping OCR tiles often read the same label twice, with slightly different spelling.
        if any(np.hypot(center[0]-a, center[1]-b) < .006 * height for a, b in centers):
            continue
        tokens.add(text)
        centers.append(center)
    return len(tokens) >= 3


def damaged_effects(labels, source, output):
    """Check even a label so badly damaged that the final OCR missed it."""
    return sorted({token for token, _, _, _, _, sl, inside in labels
                   if not np.array_equal(source[sl][inside], output[sl][inside])})


def duplicate_effects(suppressed, reads, source, output):
    """An English label that reappears at its donor position after compositing."""
    found = []
    for hit in reads:
        token = norm_text(hit["text"])
        if len(token) < 3:
            continue
        x, y, w, h = (hit[key] for key in ("x", "y", "w", "h"))
        if not any(token == norm_text(t) and abs(x+w/2-cx) < .4*ew and abs(y+h/2-cy) < .6*eh
                   for cx, cy, ew, eh, t in suppressed):
            continue
        sl = np.s_[max(0, int(y)):max(0, int(y+h)), max(0, int(x)):max(0, int(x+w))]
        # The Portuguese edition can use the very same spelling in the same place.
        delta = cv2.absdiff(source[sl], output[sl]) if source[sl].size else None
        if delta is not None and (delta > 50).mean() > .04:
            found.append(hit["text"])
    return sorted(set(found))


def verify_pages(files, min_box=TINY_BOX, latin=None, results=None, reads=None):
    """Re-OCR the patched pages; return ([remaining line, ...], ignored tiny detection count).

    Lines are dicts with page/text/x/y/w/h, sorted by page and position. Returns (None, 0) when
    the Lens pass fails, so a failed OCR is never reported as "no Thai left".
    """
    residue = lens_residue(list(files), latin, reads)
    if not residue or residue.keys() != files.keys():
        return None, 0
    remaining, ignored = [], 0
    for f, boxes in residue.items():
        img = cv2.imread(f) if boxes and latin is not None and results else None
        if img is not None:
            aligned, valid = map(_unpack_img, results[files[f]])
        for b in boxes:
            if latin is None and tiny_detection(b, min_box):
                ignored += 1
                continue
            if img is not None and shared_art(img, aligned, valid, b):
                ignored += 1
                continue
            remaining.append({"page": files[f], "text": b["text"], "x": int(b["x"]),
                              "y": int(b["y"]), "w": int(b["w"]), "h": int(b["h"])})
    remaining.sort(key=lambda r: (r["page"], r["y"], r["x"]))
    return remaining, ignored


def patch_residue(out, en_all, en_valid, boxes, pad=8, *, labels=()):
    for b in boxes:
        x0, y0 = max(0, int(b["x"]) - pad), max(0, int(b["y"]) - pad)
        x1, y1 = int(b["x"] + b["w"]) + pad, int(b["y"] + b["h"]) + pad
        if any(sl[0].start < y1 and sl[0].stop > y0 and sl[1].start < x1 and sl[1].stop > x0
               and ink[max(0,y0-sl[0].start):y1-sl[0].start, max(0,x0-sl[1].start):x1-sl[1].start].any()
               for *_,sl,ink in labels):
            # Leave the conflict visible for final OCR and fail closed.
            continue
        sel = en_valid[y0:y1, x0:x1] > 0
        out[y0:y1, x0:x1][sel] = en_all[y0:y1, x0:x1][sel]


def clear_beyond(out, en_valid, lines, labels=()):
    """Remove the source's lettering on bare paper past the edge of the English page, which has nothing to put there.

    A label at the foot of the page can lie half inside, so that only its upper half was replaced.
    Returns the boxes of the lines it changed.
    """
    import visual_qa

    height, width = out.shape[:2]
    done = []
    for line in lines:
        if not re.search(r"[^\W\d_]{2}", line["text"]) or re.search(r"[぀-ヿ一-鿿]", line["text"]):
            continue  # Japanese effects stay.
        x, y, w, h = (int(round(line[k])) for k in ("x", "y", "w", "h"))
        pad = max(6, round(.4 * h))
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        beyond = en_valid[y0:y1, x0:x1] == 0
        if not beyond.any() or any(
                sl[0].start < y1 and sl[0].stop > y0 and sl[1].start < x1 and sl[1].stop > x0 for *_, sl, _ in labels):
            continue
        gray = visual_qa.gray(out[y0:y1, x0:x1])
        ink = ((gray < 200) & beyond).astype(np.uint8)
        count, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
        letters = []
        for j in range(1, count):
            a, b, c, d, _ = stats[j]
            # What runs on past the line is drawing. The page's own edge cuts nothing off.
            if (a == 0 or a + c == x1 - x0 or b == 0 or b + d == y1 - y0 and y1 < height
                    or d > 1.2 * h or c > 2.5 * h):
                continue
            if y - y0 - 2 <= b + d / 2 <= y - y0 + h + 2 and x - x0 - 2 <= a + c / 2 <= x - x0 + w + 2:
                letters.append(j)
        mask = cv2.dilate(np.isin(ids, letters).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        around = beyond & ~mask
        if not letters or not around.any() or (gray[around] > 235).mean() < .9:
            continue
        out[y0:y1, x0:x1][mask] = 255
        done.append((x0, y0, x1, y1))
    return done


def announce(out, pages, whole=True, unsure=()):
    """Say which pages are made, for whoever goes on with them while others are being made or checked.

    A check may still change a page, so that its digest says which one is meant. whole: no more will be named.
    unsure are those which the last checks often change, the title and the end.
    """
    rows = [dict(page=k, sha256=hashlib.sha256((out / f"{k:03d}.png").read_bytes()).hexdigest(),
                 suppressed_labels=labels, english=english, unsure=k in unsure) for k, (labels, english) in sorted(pages.items())]
    part = out / "ahead.part"
    part.write_text(json.dumps(rows, ensure_ascii=False))
    os.replace(part, out / "ahead.json")
    if whole:
        (out / "ahead.all").touch()


def write_page(path, image):
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1] if str(path).lower().endswith(".png") else []
    if not cv2.imwrite(str(path), image, params):
        raise OSError(f"cannot write {path}")


class PageStates:
    """Finished pages of an interrupted run, with all which the closing checks need of them.

    The PNG is part of the state: the closing repairs change the file in the output folder.
    """

    def __init__(self, folder, stamp):
        self.folder, self.stamp = Path(folder), stamp
        self.folder.mkdir(exist_ok=True)

    def path(self, k):
        return self.folder / f"{k:03d}.pkl"

    def load(self, k):
        try:
            stamp, state = pickle.loads(self.path(k).read_bytes())
        except (OSError, EOFError, ValueError, pickle.UnpicklingError):
            return None
        return state if stamp == self.stamp else None

    def labels(self, k):
        """The removed effects of a page, without loading all of its state."""
        return json.loads(self.path(k).with_suffix(".json").read_text())

    def save(self, k, state):
        # First, because whoever sees the state reads this as well.
        self.path(k).with_suffix(".json").write_text(json.dumps(
            sorted({s[-1] for s in state["values"].get("suppressed", ())}), ensure_ascii=False))
        part = self.path(k).with_suffix(".part")
        part.write_bytes(pickle.dumps((self.stamp, state)))
        os.replace(part, self.path(k))


def copy_english(path, dest, decoded=None):
    if path.suffix.lower() == ".png":
        shutil.copyfile(path, dest)
    else:
        write_page(dest, decoded if decoded is not None else read(path))


def illustrated_cover(lines, height):
    """A reader illustration with production credits, distinct from a story title."""
    top = [l['text'] for l in lines if l['box'][1] < .5 * height]
    bottom = [l['text'] for l in lines if l['box'][1] > .7 * height]
    return (any(re.search(r'\bchapter\s*\d+', s, re.I) for s in top)
            and any(re.search(r'\b(?:reader|cover)\s+request\b', s, re.I) for s in bottom)
            and any(re.search(r'\b(?:translation|lettering)\s*:', s, re.I) for s in bottom))


def verified_source_replacements(report, english, sources, *, inserts=()):
    """Map existing English source slots to verified renders, preserving archive order.

    For an existing high-resolution English archive, its colour pages and
    inserts stay in place. Require an exact approved sample for unmatched
    donor front matter. A failed story page must never become a downgrade.
    """
    if not report.get('verified') or report.get('remaining') != [] or report.get('integrity_errors') != []:
        raise ValueError('incomplete verification')
    pages = report['pages']
    if [i for p in pages for i in p['english']] != list(range(len(english))):
        raise ValueError('English page order or coverage')
    mapped = {}
    for j, p in enumerate(pages):
        ids, src, reason = p['english'], p['source'], p['reason']
        if not 1 <= len(ids) <= 2 or p.get('failures') or p['first_output'] != j:
            raise ValueError('failed or expanded page')
        if src is None and len(ids) == 1:
            donor = english[ids[0]]
            if reason == 'colour' and is_coloured_page(read(donor)):
                continue
            if reason == 'unmatched' and not mapped and donor.read_bytes() in inserts:
                continue
        if reason or type(src) is not int or not 0 <= src < len(sources) or src in mapped:
            raise ValueError('unverified story page or duplicate source')
        if any(is_coloured_page(read(english[i])) for i in ids):
            raise ValueError('unexpected colour donor')
        mapped[src] = j
    if not mapped or list(mapped) != sorted(mapped):
        raise ValueError('missing or reordered source pages')
    first = next(iter(mapped))
    for i, path in enumerate(sources):
        image = read(path)
        if i in mapped:
            if is_coloured_page(image):
                raise ValueError('unexpected colour replacement')
            p = pages[mapped[i]]
            if i == first and len(p['english']) == 1 and illustrated_cover(p.get('lines', []), image.shape[0]):
                del mapped[i]
        elif not is_coloured_page(image) and image.min() < 245:
            raise ValueError('unmatched source artwork')
    if not mapped:
        raise ValueError('no story pages to replace')
    return mapped


def common_title(english, source, en_path, src_path, gain):
    """Recognise an isolated, identically worded title in a shared printed frame."""
    def frame(image):
        if is_coloured_page(image):
            return None
        a = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        H, W = a.shape
        x, y, w, h = cv2.boundingRect((a < 80).astype(np.uint8))
        if not (.25*W < w < .85*W and .045*H < h < .15*H and 2.5 < w/h < 7
                and (y+h < .3*H or y > .7*H)):
            return None
        outside = a.copy()
        outside[max(y-3, 0):y+h+3, max(x-3, 0):x+w+3] = 255
        if np.any(outside < 150) or (outside < 200).mean() > .005:
            return None
        stamp = cv2.resize(a[y:y+h, x:x+w], (256, 72), interpolation=cv2.INTER_AREA)
        rim = np.ones(stamp.shape, bool)
        rim[15:-15, 12:-12] = False
        border = cv2.GaussianBlur(stamp, (0, 0), 1.5)[rim]
        if border.std() < 25:
            return None
        return np.array([x/W, y/H, w/W, h/H]), border, (x, y, w, h)

    left, right = frame(english), frame(source)
    if not left or not right or min(np.divide(source.shape[:2], english.shape[:2])) < gain:
        return None
    if np.max(np.abs(left[0]-right[0])) > .04:
        return None
    correlation = float(np.corrcoef(left[1], right[1])[0, 1])
    if not correlation >= .88:
        return None
    reads = EnglishWords([en_path, src_path], scale=1, script=re.compile(r"\S")).result() or {}
    def title(path, bounds):
        x, y, w, h = bounds
        tokens = []
        for read in reads.get(path, []):
            text = read['text']
            if not re.fullmatch(r'[a-zA-Z -]+', text):
                return None
            if (abs(read['y'] + read['h']/2 - y - h/2) > .15*h
                    or not x <= read['x'] + read['w']/2 <= x+w):
                return None
            tokens.append((norm_text(text), read['w']))
        if not tokens:
            return None
        full, width = max(tokens, key=lambda pair: len(pair[0]))
        if len(full) >= 7 and width > .7*w and all(t and t in full for t, _ in tokens):
            return full
        return None

    text = title(en_path, left[2])
    if text and text == title(src_path, right[2]):
        return dict(text=text, frame_correlation=round(correlation, 4))
    return None


def lone_mark(image):
    """The one small print of an otherwise empty gray page, such as the series logo, or None."""
    if is_coloured_page(image):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # The edge of the paper can show as a thin dark line along a side.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 225).astype(np.uint8))
    x, y, w, h = stats[:, :4].T
    line = ((w <= .01*gray.shape[1]) & ((x == 0) | (x + w == gray.shape[1]))
            | (h <= .01*len(gray)) & ((y == 0) | (y + h == len(gray))))
    line[0] = False
    gray[line[labels]] = 255
    x, y, w, h = cv2.boundingRect((gray < 100).astype(np.uint8))
    rest = gray.copy()
    rest[max(y-10, 0):y+h+10, max(x-10, 0):x+w+10] = 255
    if not 0 < h <= .3*len(gray) or w < .2*gray.shape[1] or rest.min() < 225:
        return None
    return image[max(y-10, 0):y+h+10, max(x-10, 0):x+w+10]


def blank_sheet(image):
    """Whether nothing at all is printed on the page."""
    return not is_coloured_page(image) and cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).min() >= 225


def same_logo(english, source, en_path, src_path, gain):
    """An otherwise empty page with the series logo, which both editions print in their own place."""
    left, right = lone_mark(english), lone_mark(source)
    if left is None or right is None:
        return None
    M, inliers = match(Feat(left), Feat(right))
    if M is None or inliers < 100 or np.hypot(M[0, 0], M[1, 0]) < gain:
        return None
    moved = cv2.warpAffine(left, M, right.shape[1::-1], flags=cv2.INTER_CUBIC, borderValue=(255,)*3)
    soft = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (0, 0), 2).ravel() for i in (moved, right)]
    correlation = float(np.corrcoef(*soft)[0, 1])
    if not correlation > .9:
        return None
    reads = EnglishWords([en_path, src_path], scale=1, script=re.compile(r"\S")).result() or {}
    ours, theirs = ({norm_text(r['text']) for r in reads.get(p, [])} for p in (en_path, src_path))
    if not theirs or not theirs <= ours:  # Nothing on the page may be left in the other language.
        return None
    return dict(text=' '.join(sorted(theirs)), logo_correlation=round(correlation, 4))


def isolated_logo(image):
    """A single mark near the foot of an otherwise empty sheet."""
    if is_coloured_page(image):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    x, y, w, h = cv2.boundingRect((gray < 100).astype(np.uint8))
    if not (.3*W < w < .8*W and .04*H < h < .13*H and y > .78*H
            and 3 < w/h < 9 and min(x, W-x-w, H-y-h) > 12):
        return None
    margin = gray.copy()
    margin[y-10:y+h+10, x-10:x+w+10] = 255
    if margin.min() < 235 or np.mean(margin) < 253:
        return None
    return x, y, w, h


def alternate_logo(english, sources, i, j, folders, gain):
    """Use native Latin print in a bounded single-page gap, never translated prose."""
    en, base = read(english[i]), read(sources[j])
    left, right = isolated_logo(en), isolated_logo(base)
    if not left or not right:
        return None

    def word(lines, bounds):
        x, y, w, h = bounds
        found = set()
        for line in lines:
            t = line['text'].strip()
            if (not re.fullmatch('[A-Z]{3,}', t) or abs(line['y']+line['h']/2-y-h/2) > .15*h
                    or not x <= line['x']+line['w']/2 <= x+w):
                return None
            found.add(t)
        longest = max(found, key=len, default='')
        if len(longest) >= 9 and all(t in longest for t in found) and any(
                l['text'].strip() == longest and .9*w < l['w'] < 1.1*w for l in lines):
            return longest
        return None

    for folder in folders:
        pages = list_pages(folder)
        if not 0 < j < len(pages)-1:
            continue
        donor = read(pages[j])
        rect = isolated_logo(donor)
        if not rect or min(np.divide(donor.shape[:2], en.shape[:2])) < gain:
            continue
        x, y, w, h = rect
        if w < gain*left[2] or h < gain*left[3]:
            continue
        if any(match(Feat(read(english[i+d])), Feat(read(pages[j+d])))[1] < 100 for d in (-1, 1)):
            continue
        reads = EnglishWords([english[i], pages[j]], scale=1, script=re.compile(r"\S")).result() or {}
        token = word(reads.get(english[i], []), left)
        if not token or token != word(reads.get(pages[j], []), rect):
            continue
        # Transfer only the intact logo and its antialiased rim, at native scale.
        canvas = np.full_like(base, 255)
        H, W = base.shape[:2]
        u = round((x+w/2)*W/donor.shape[1] - w/2)
        v = round((y+h/2)*H/donor.shape[0] - h/2)
        if min(u, v, W-u-w, H-v-h) < 10:
            continue
        canvas[v-10:v+h+10, u-10:u+w+10] = donor[y-10:y+h+10, x-10:x+w+10]
        return canvas, dict(text=token, donor=str(pages[j]), sha256=hashlib.sha256(canvas).hexdigest())
    return None


def title_candidate(pairs, i):
    """Only a single unaccounted page bounded by strong registrations."""
    if not 0 < i < len(pairs)-1:
        return None
    _, prev, a, n = pairs[i-1]
    _, following, b, m = pairs[i+1]
    if (type(prev) is int and type(following) is int and following == prev+2
            and a is not None and b is not None and min(n, m) >= 100):
        return prev+1
    return None


def finish_verification(out, plan, en_pages, sources, reports, remaining, *, strict=False):
    """Keep failed strict composites for review without inserting fallback pages."""
    final, pages, held = [], [], []
    for k, (indices, src, reason) in enumerate(plan):
        info = reports.get(k, {})
        info.update(english=indices, source=src, first_output=len(final), reason=reason)
        pages.append(info)
        if strict and src is None and reason == "colour" and not is_coloured_page(read(en_pages[indices[0]])):
            # A coloured foreign page or the other leaf of a spread can
            # trigger a copy even when this English leaf is grayscale.
            info["reason"] = reason = "grayscale colour mismatch"
        if strict and (info.get("failures") or (src is None and reason not in ("colour", "logo page"))):
            held.append(k)
            info["reason"] = reason or "held hybrid"
            info["review_file"] = f"held/{k:03d}.png"
            final.append((indices, src, info["reason"]))
        elif info.get("failures"):
            info["reason"] = "visual fallback"
            final.extend(([i], None, "visual fallback") for i in indices)
        else:
            final.append((indices, src, reason))
    # An expanded spread only moves later pages right. Never overwrite a pending input.
    for k in reversed(range(len(plan))):
        info = pages[k]
        j = info["first_output"]
        if info["reason"] == "visual fallback":
            for i in info["english"]:
                copy_english(en_pages[i], out / f"{j:03d}.png")
                print(f"page {j:03d}: copied English {i:03d} (visual fallback)")
                j += 1
        elif j != k:
            (out / f"{k:03d}.png").replace(out / f"{j:03d}.png")
        debug = out / f"debug_{k:03d}.jpg"
        if j != k and debug.exists():
            debug.replace(out / f"debug_{info['first_output']:03d}.jpg")
    errors = []
    if [i for ids, _, _ in final for i in ids] != list(range(len(en_pages))):
        errors.append("English page order or coverage")
    by_output = {p["first_output"]: p for p in pages}
    for k, (indices, src, _) in enumerate(final):
        img = read(out / f"{k:03d}.png")
        # Spreads can expand into multiple copies before this page.
        # Check the bytes actually printed after repairs and reordering.
        page = by_output.get(k, {})
        accepted = [r for r in page.get("comic_vision", {}).get("vector_type", [])
                    if r["accepted"]]
        outlines = [part for key in ("outlined_extensions", "outlined_titles")
                    for part in page.get("comic_vision", {}).get(key, [])]
        if (accepted or outlines) and src is not None:
            import visual_qa
            printed = visual_qa.gray(img)
            for part in outlines:
                x, y, u, v = part["box"]
                part["intact"] = hashlib.sha256(printed[y:v, x:u].tobytes()).hexdigest() == part["digest"]
                if not part["intact"]:
                    errors.append(f"page {k}: altered outlined caption at {part['box']}")
                    page.setdefault("failures", []).append(
                        dict(checks=["altered outlined caption"], box=part["box"]))
            for line in accepted:
                import vector_type
                line["intact"] = vector_type.line_digest(printed, line) == line["digest"]
                if not line["intact"]:
                    errors.append(f"page {k}: altered vector lettering at {line['box']}")
                    page.setdefault("failures", []).append(
                        dict(checks=["altered vector lettering"], box=line["box"]))
            if strict and k not in held and page.get("failures"):
                held.append(k)
                page.update(reason="held hybrid", review_file=f"held/{k:03d}.png")
                final[k] = (indices, src, page["reason"])
        if src is None:
            if not np.array_equal(img, read(en_pages[indices[0]])):
                errors.append(f"page {k}: English copy differs")
        elif page.get("alternate_logo") and hashlib.sha256(img).hexdigest() != page["alternate_logo"]["sha256"]:
            errors.append(f"page {k}: alternate logo pixels differ")
        elif page.get("shared_title") and not np.array_equal(img, read(sources[src])):
            errors.append(f"page {k}: shared title pixels differ")
        elif img.shape != read(sources[src]).shape:
            errors.append(f"page {k}: source dimensions differ")
    if remaining is not None:
        remaining = [dict(r, page=pages[r["page"]]["first_output"]) for r in remaining
                     if strict or not pages[r["page"]].get("failures")]
    if held:
        (out / "held").mkdir(exist_ok=True)
        for k in held:
            (out / f"{k:03d}.png").replace(out / pages[k]["review_file"])
            print(f"page {k:03d}: withheld for review ({pages[k]['reason']})")
    passed = remaining == [] and not errors and not held
    report = dict(verified=passed, pages=pages, remaining=remaining, integrity_errors=errors)
    if held:
        report["held_pages"] = held
    path = out / "verification.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(f"visual: {sum(len(p.get('repairs', [])) for p in pages)} line repairs, "
          f"{len(held) + sum(p['reason'] == 'visual fallback' for p in pages)} rejected pages, "
          f"{sum(len(p.get('ocr_disagreements', [])) for p in pages)} OCR disagreements, report {path}")
    for error in errors:
        print(f"verify: {error}")
    return final, remaining, passed


def main(argv=None):
    """Render the chapter. Return its output plan, or None if requested verification failed."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("en_dir")
    ap.add_argument("th_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--debug", action="store_true", help="also write mask overlays")
    ap.add_argument("--keep-sfx", action="store_true", default=keep_source_sfx(),
                    help="retain identified source sound effects and suppress their English counterparts")
    ap.add_argument("--vector-fonts", type=Path, metavar="FILE",
                    help="fit verified dialogue using a local TTF, OTF, Wild Words ZIP or Meanwhile ZIP")
    ap.add_argument("--keep-scan", action="store_true",
                    help="use --vector-fonts only to read lines. retype.py sets the type of the finished pages")
    ap.add_argument("--font-inventory", type=Path, metavar="JSON",
                    help="compare local inventory faces per line against the --vector-fonts baseline")
    ap.add_argument("--type-series", help="lettering profile name, inferred from English page names by default")
    ap.add_argument("--type-model", type=Path, metavar="FILE",
                    help="trained font face and blur estimator")
    ap.add_argument("--comic-vision", type=Path, metavar="WEIGHTS",
                    help="local RT-DETRv2 comic model for verified Portuguese SFX runs")
    ap.add_argument("--src-lang", default="th",
                    help="language of the high-res source edition (default: th). Any other value is "
                         "treated as Latin script (fr, es...): leftover source text is then found by "
                         "matching Lens lines on the source page instead of by script")
    ap.add_argument("--replace-english", action="store_true",
                    help="replace lettering on an existing English source scan with the English donor; "
                         "use with a high-resolution TCB/source chapter")
    ap.add_argument("--no-lens", action="store_true", help="skip the Google Lens leftover-Thai check")
    ap.add_argument("--verify", action="store_true",
                    help="check lettering, artwork, OCR and page integrity and write verification.json")
    ap.add_argument("--strict-chapter", action="store_true",
                    help="require verification and withhold non-colour fallback pages")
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
    ap.add_argument("--resume", action="store_true",
                    help="keep the state of each finished page in the output folder and continue there. "
                         "The caller must use a new folder for other inputs, options or code")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes which make pages at once, with --resume (about 3 GB of memory each)")
    a = ap.parse_args(argv)
    if a.workers > 1 and not a.resume:
        ap.error("--workers needs --resume")
    if a.strict_chapter:
        a.verify = True
    if a.font_inventory and not a.vector_fonts:
        ap.error("--font-inventory requires --vector-fonts")
    if a.type_model and not a.vector_fonts:
        ap.error("--type-model requires --vector-fonts")
    if a.vector_fonts and not a.comic_vision:
        ap.error("--vector-fonts requires --comic-vision")
    if a.comic_vision and (not a.verify or not a.keep_sfx or a.src_lang != "pt"
                           or a.replace_english or a.no_rebuild):
        ap.error("--comic-vision requires --verify --keep-sfx --src-lang pt and background reconstruction")
    if a.replace_english:
        a.src_lang = "en"
    if a.verify:
        if a.no_lens or a.no_words:
            ap.error("--verify requires Lens and English word boxes")
        # Also support python -P transplant.py.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import visual_qa

    en_pages, th_pages = list_pages(a.en_dir), list_pages(a.th_dir)
    if not en_pages or not th_pages:
        sys.exit("no pages found")
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Lens takes its time over the network. The pages are read from the first moment on.
    early = None
    if a.workers > 1 and LENS_CACHE and not (a.no_lens or a.no_words):
        def read_both():
            for reading in [EnglishWords(en_pages), EnglishWords(th_pages, scale=1)]:
                reading.result()

        early = threading.Thread(target=read_both)
        early.start()
    split = a.workers > 1
    fonts = None
    if a.vector_fonts:
        import vector_type
        series = a.type_series or vector_type.infer_series(en_pages[0])

        def load_fonts():
            return vector_type.Typesetter(
                a.vector_fonts,
                None if a.keep_scan else a.type_model,
                "cpu" if split else None,
                series=series,
                inventory=a.font_inventory,
                dialogue_only=a.keep_scan,
            )
    with ThreadPoolExecutor(max_workers=7) as ex:  # OpenCV works outside the interpreter lock.
        if a.vector_fonts and split:
            fonts = ex.submit(load_fonts)
        feats = list(ex.map(lambda p: Feat(read(p)), [*en_pages, *th_pages]))
        en_feats, th_feats = feats[:len(en_pages)], feats[len(en_pages):]
        del feats
        pairs = pair_pages(en_feats, th_feats, pool=ex if split else None)

    for i, k, M, n in pairs:
        if k is None:
            print(f"{en_pages[i].name} UNMATCHED ({n})")
        else:
            for src in k if isinstance(k, tuple) else (k,):
                print(f"{en_pages[i].name} -> {th_pages[src].name} ({n} inliers)")

    # English defines the reading order. A complete grayscale spread occupies one
    # slot. Copies always get one slot per English original, even on a spread.
    plan = list(output_plan(pairs, en_feats, th_feats, a.min_gain))
    strict = a.strict_chapter or (a.keep_sfx and a.src_lang == "pt")
    if out in (Path(a.en_dir).resolve(), Path(a.th_dir).resolve()):
        sys.exit("output directory must be separate from the input chapters")
    if any(int(p.stem) >= len(plan) for p in out.glob("*.png") if p.stem.isdecimal()):
        sys.exit("stale numbered pages in output directory, use a fresh directory")
    inputs = {}
    source_index = {}
    shared_titles = {}
    for k, (indices, src, reason) in enumerate(plan):
        if src is None:
            i, = indices
            dest = out / f"{k:03d}.png"
            if strict and reason in ("unmatched", "sparse title") and not a.keep_sfx and not a.replace_english:
                candidate = title_candidate(pairs, i)
                if candidate is not None:
                    title = common_title(en_feats[i].img, th_feats[candidate].img,
                                         en_pages[i], th_pages[candidate], a.min_gain)
                    title = title or same_logo(read(en_pages[i]), read(th_pages[candidate]),
                                               en_pages[i], th_pages[candidate], a.min_gain)
                    if title:
                        copy_english(th_pages[candidate], dest, th_feats[candidate].img)
                        plan[k] = (indices, candidate, None)
                        shared_titles[k] = dict(shared_title=title, lines=[], failures=[])
                        print(f"page {k:03d}: matching title page, source pixels preserved")
                        continue
                    foreign = read(th_pages[candidate])
                    if lone_mark(read(en_pages[i])) is not None and (lone_mark(foreign) is not None or blank_sheet(foreign)):
                        # Each edition drew a logo of its own, or one left the sheet blank, and nothing else is on the page.
                        reason = "logo page"
                        plan[k] = (indices, None, reason)
                elif lone_mark(read(en_pages[i])) is not None:
                    # Beside a double page in colour it cannot be said which sheet belongs to it. It is but the title.
                    reason = "logo page"
                    plan[k] = (indices, None, reason)
            if (strict and reason in ("unmatched", "sparse title") and a.keep_sfx and a.comic_vision
                    and a.donor and not a.no_rebuild and (candidate := title_candidate(pairs, i)) is not None):
                logo = alternate_logo(en_pages, th_pages, i, candidate, a.donor, a.min_gain)
                if logo:
                    canvas, record = logo
                    gray = visual_qa.gray(canvas)
                    issues, warnings = visual_qa.audit_print(gray, gray, gray, [])
                    write_page(dest, canvas)
                    plan[k] = (indices, candidate, None)
                    shared_titles[k] = dict(alternate_logo=record, lines=[], failures=issues,
                                            comic_vision=dict(warnings=warnings))
                    print(f"page {k:03d}: verified native title from {record['donor']}")
                    continue
            copy_english(en_pages[i], dest, en_feats[i].img)
            print(f"page {k:03d}: copied English {i:03d} ({reason})")
            continue
        source_index[k] = src
        inputs[k] = [(i, en_feats[i].img, pairs[i][2]) for i in indices]
    if not inputs:
        if a.verify:
            plan, _, passed = finish_verification(out, plan, en_pages, th_pages, shared_titles, [], strict=strict)
            if not passed:
                return None
        print(f"wrote {len(plan)} pages to {out}")
        return plan

    # Only hybrid pages enter the expensive passes. Release the descriptors
    # and skipped images before allocating alignment and lettering buffers.
    source_images = {k: th_feats[src].img for k, src in source_index.items()}
    source_pages = {k: th_pages[src] for k, src in source_index.items()}
    del en_feats, th_feats
    scales = [np.hypot(M[0, 0], M[1, 0]) for entries in inputs.values() for _, _, M in entries]
    print(f"resolution gain: {np.median(scales):.2f}x")

    # Each worker loads its own models. Asking whether there is a card must not start a session here.
    from page_workers import Ahead, Later, ask, asking, share_pages, tidy, turns, wide_pages
    if split:
        os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
        sr = Later(lambda: SuperRes(a.sr), screentone="mangajanai" in str(a.sr).lower()) if a.sr else None
    else:
        sr = SuperRes(a.sr) if a.sr else None
    donors = Donors(a.donor) if a.donor and not a.no_rebuild else None
    detector = None
    vision_data = {}
    typesetter = None
    if a.vector_fonts:
        typesetter = fonts.result() if fonts else load_fonts()
    if a.comic_vision:
        import comic_vision
        detector = Later(lambda: comic_vision.Detector(a.comic_vision, a.comic_vision.parent / "vision-cache"))
        if not split:
            print(f"comic vision: {detector.device} {detector.dtype}")
    if donors:
        print(f"donor editions: {len(a.donor)} ({', '.join(str(len(e)) for e in donors.eds)} pages)")

    results = {}
    proofs = {}
    badges = {}
    footer_masks = {}
    footer_effects = {}
    badge_conflicts = set()
    sfx_heights = {}
    effect_lines = {}
    import reverse_effect
    effect_probes = {}
    suppressed = {}
    end_fill = {}  # page -> source end-plate rects filled from a donor
    unresolved_end = set()
    # prep maps output indices to [(en index, en, Wf, Ws, S, a)].
    # ECC runs in OpenCV without the GIL: the pages are refined side by side
    # (ECC holds little memory, so it gets more threads than the compositing below)
    with ThreadPoolExecutor(max_workers=max(PAGE_WORKERS, REFINE_WORKERS)) as ex:
        refined = ex.map(lambda kv: [(i, en, *refine(source_images[kv[0]], en, M)) for i, en, M in kv[1]],
                         list(inputs.items()))
        prep = dict(zip(inputs, refined))

    used = sorted({i for k in prep for i, *_ in prep[k]})
    order = list(prep)
    if donors:
        donors.measure([(cv2.cvtColor(source_images[k], cv2.COLOR_BGR2GRAY), source_index[k]) for k in order])
    # Lens reads the English pages in the background while the GPU upscales them
    if early:
        early.join()  # What it has read is in the cache now.
    lens_words = EnglishWords([en_pages[i] for i in used]) if not (a.no_lens or a.no_words) else None
    # A Latin-script source can't be told from English by script: read its own lines once, to
    # recognise them later on the output
    latin_src = a.src_lang != "th"
    # Every source page is read too: its own lines join the lettering mask, so letters too faint
    # to differ much from the English page (small sound effects on screentone) still go
    src_lines = (EnglishWords([source_pages[k] for k in sorted(prep)], scale=1, script=LATIN if latin_src else THAI)
                 if not a.no_lens else None)

    samples_by_page = {k: [black_samples(asc, en, Ws) for _, en, Wf, Ws, S, asc in prep[k]] for k in sorted(prep)}
    samples = [v for k in sorted(prep) for v in samples_by_page[k]]
    if a.no_black_fix:
        B, src, n = 0, "none", 0
    elif a.black is not None:
        B, src, n = max(0, min(254, a.black)), "override", 0
    else:
        B, src, n = black_point(np.concatenate(samples) if samples else np.zeros(0, np.uint8),
                                [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in source_images.values()])
        B = max(0, min(60, B))
    print(f"black point: {B} (source: {src}, {n} samples)")
    lut = levels_lut(B)

    # Editions can mix scans with different black levels in one chapter. A chapter-wide
    # LUT can crush the shadows on a color/title page whose own black point is lower.
    # Measure each mapped source page independently and keep the chapter value only for
    # pages without enough black reference pixels.
    page_black = {}
    if a.no_black_fix:
        page_black = {k: 0 for k in prep}
    elif a.black is not None:
        page_black = {k: B for k in prep}
    else:
        for k in prep:
            page_samples = [v for v in samples_by_page[k] if v.size]
            if page_samples:
                bk, _, _ = black_point(np.concatenate(page_samples),
                                       [cv2.cvtColor(source_images[k], cv2.COLOR_BGR2GRAY)])
                page_black[k] = max(0, min(60, bk))
            else:
                page_black[k] = B
    if page_black and len(set(page_black.values())) > 1:
        counts = {}
        for value in page_black.values():
            counts[value] = counts.get(value, 0) + 1
        print("page black points: " + ", ".join(f"{value}={count}" for value, count in sorted(counts.items())))

    # A manga model redraws a regular halftone grid convincingly, so then it gets all lettering and
    # each patch's brightness is matched to the Thai print. Random stipple it turns into fine soft
    # dots, so there it only gets flat regions (bubbles), like the anime models.
    regular = False
    if sr and sr.screentone:
        per = halftone_periodicity([cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in source_images.values()])
        regular = per >= HALFTONE_REGULAR
        print(f"screentone: {'regular halftone' if regular else 'random stipple'} (periodicity {per:.0f}): "
              + ("model on all lettering, brightness matched" if regular else "model in bubbles only"))

    # Upscale every English page once, already shrunk to the Thai scale (~1.8x), so the 4x output
    # isn't kept around; spread halves share their English page.
    # A worker thread runs the GPU while the main thread composites earlier pages (torch and
    # OpenCV both release the GIL), so a chapter takes about as long as its upscaling alone.
    sr_pages = {}
    sr_stats = {"time": 0.0, "peak": 0}
    # Found here already: a finished page needs no upscaling.
    states = PageStates(out / "state", [str(p) for p in (*en_pages, *th_pages)]) if a.resume else None
    kept = {k: state for k in prep if (state := states.load(k)) is not None} if states else {}
    if kept:
        print(f"resumed {len(kept)} finished page(s)")
    if sr:

        def upscale_one(i, en, S):
            if asking():
                return ask("upscale", i, en, S)
            up = sr.upscale(en)
            sr_stats["time"] += sr.last_time
            sr_stats["peak"] = max(sr_stats["peak"], sr.peak)
            print(f"sr: page {i:03d} upscaled in {sr.last_time:.2f}s, peak {sr.peak / 2**20:.0f} MiB", flush=True)
            shrink = en.shape[1] / up.shape[1] / S
            return cv2.resize(up, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)

        sr_pool = ThreadPoolExecutor(max_workers=1)
        for k in sorted(set(prep) - set(kept)) if not split else ():
            for i, en, Wf, Ws, S, asc in prep[k]:
                if i not in sr_pages:
                    sr_pages[i] = sr_pool.submit(upscale_one, i, en, S)
        sr_pool.shutdown(wait=False)

    words = None
    words_complete = lens_words is None
    if lens_words is not None:
        found = lens_words.result()
        if found is not None:
            words_complete = all(en_pages[i] in found for i in used)
            words = {i: found.get(en_pages[i], []) for i in used}
            print(f"lens words: {sum(len(v) for v in words.values())} English line(s) on {len(used)} page(s)")
    plates = {}
    footer_print = None
    last = len(en_pages) - 1
    if words and last in words:
        plate_rx = SAME_LANGUAGE_END_PLATE if a.replace_english else END_PLATE
        plates[last] = end_plate(inputs[len(plan) - 1][-1][1], words[last], plate_rx)
        if a.keep_sfx and a.src_lang == "pt":
            footer_print = english_footer(inputs[len(plan) - 1][-1][1], words[last])
        words[last] = without_end_plate(words[last], plate_rx)
        if plates[last]:
            print(f"end plate: {len(plates[last])} on English page {last:03d}, left out")

    del inputs
    notice_sources = ([(en_pages[i], [b.copy() for b in rows]) for i, rows in sorted(words.items())]
                      if words and detector else ())
    src_found = (src_lines.result() or {}) if src_lines is not None else {}
    if src_lines is not None:
        print(f"lens source lines: {sum(len(v) for v in src_found.values())} on {len(src_found)} page(s)")
    clip_num = clip_den = 0
    # Pages made without all reading results must not outlive this run.
    if states and not (words and words_complete and len(src_found) == len(prep)):
        states = None
    page_values = dict(results=results, proofs=proofs, vision_data=vision_data, badges=badges,
                       footer_masks=footer_masks, footer_effects=footer_effects, sfx_heights=sfx_heights,
                       effect_lines=effect_lines, effect_probes=effect_probes, suppressed=suppressed,
                       end_fill=end_fill)
    page_sets = dict(badge_conflicts=badge_conflicts, unresolved_end=unresolved_end)

    def detected(view):
        """Boxes of lettering which the vision model finds."""
        return ask("detect", view) if asking() else detector.page(view)

    def page_state(k):
        """The page from the last run, or a new one which the next run can take over."""
        state = kept.pop(k, None)
        if state is None:
            counts = page_job(k)
            if states:
                # One dump keeps lists shared which several of these hold.
                states.save(k, dict(counts=counts, png=(out / f"{k:03d}.png").read_bytes(),
                                    sharp=donors.sharp if donors else None,
                                    values={n: d[k] for n, d in page_values.items() if k in d},
                                    sets=[n for n, d in page_sets.items() if k in d]))
            return counts
        for n, value in state["values"].items():
            page_values[n][k] = value
        for n in state["sets"]:
            page_sets[n].add(k)
        if donors:
            donors.sharp[:] = state["sharp"]
        (out / f"{k:03d}.png").write_bytes(state["png"])
        prep[k] = [(i, None, None, None, None, None) for i, *_ in prep[k]]
        del source_images[k]
        return state["counts"]

    def page_job(k):
        """One source page composited and written; returns its clip counts."""
        th = source_images[k]
        page_B = page_black.get(k, B)
        page_lut = levels_lut(page_B) if page_B != B else lut
        th_l = cv2.LUT(th, page_lut)
        dbg = out / f"debug_{k:03d}.jpg" if a.debug else None
        # the English plate is never pasted (owner, 2026-11-25); the source's own end line
        # ("CONTINUA...", "À suivre !") is lettering like any other: another edition's print
        # (Thai prints none) or a rebuild replaces it
        src_end = False
        items = []
        for i, en, Wf, Ws, S, asc in prep[k]:
            en_sr = None
            if sr:
                en_sr = sr_pages.pop(i).result() if i in sr_pages else upscale_one(i, en, S)
            items.append((en, en_sr, Wf, Ws, S, cv2.LUT(asc, page_lut)))
        if os.environ.get("MT_DUMP"):  # dev: save one page's compositing inputs
            with open(Path(os.environ["MT_DUMP"]) / f"page_{k:03d}.pkl", "wb") as fh:
                pickle.dump((th_l, items, [words[i] for i, *_ in prep[k]] if words else None,
                             regular, source_pages[k].name, src_found.get(source_pages[k], []),
                             [plates.get(i) for i, *_ in prep[k]]), fh)
        sfx_masks = None
        if a.keep_sfx and src_found.get(source_pages[k]) and not a.no_words:
            # the leftover pass below must not erase the effects kept on purpose
            page_words = [words[i] for i, *_ in prep[k]] if words else None
            affines = [Wf for _, _, Wf, *_ in prep[k]]
            Hk, Wk = th_l.shape[:2]
            en_sfx = np.min([cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), Wf, (Wk, Hk),
                                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
                             for _, en, Wf, *_ in prep[k]], axis=0)
            kana = [lens_words.kana.get(en_pages[i], []) for i, *_ in prep[k]] if lens_words else []
            sfx_masks = sfx_keep(
                cv2.cvtColor(th_l, cv2.COLOR_BGR2GRAY), src_found[source_pages[k]],
                [w for ws in page_words for w in ws] if page_words else None,
                en_src_pos(page_words, affines), en_src_lines(page_words, affines),
                en_boxes=en_src_boxes(page_words, affines), en_src=en_sfx, want_source_balloon=True,
                kana_boxes=en_src_boxes(kana, affines), want_speech=True, want_repeated_labels=True,
                want_caption=True, want_paired=True)
            keep_src, text_src, core = sfx_masks[:3]
            # A small emblem inside a translated notice can look like
            # a label. The matched rules and stacked rows establish that
            # it belongs to the document before we classify retained ink.
            if page_words:
                for ws, (_, en, warp, *_) in zip(page_words, prep[k]):
                    sign = clipped_notice(cv2.cvtColor(th_l, cv2.COLOR_BGR2GRAY), en, warp, ws,
                                          src_found[source_pages[k]])
                    if sign:
                        (left, right, end), _ = sign
                        keep_src[:end,left:right] = core[:end,left:right] = False
                        text_src[:end,left:right] = True
            sfx_heights[k] = Hk
            if latin_src and not a.replace_english:
                suppressed[k] = []
                effect_lines[k] = source_effect_lines(src_found[source_pages[k]], core, text_src,
                                                      en_src_boxes(page_words, affines))
        master_records = []
        reference_cache = None
        registration_masks = []

        def references():
            nonlocal reference_cache
            if reference_cache is None:
                import caption_layers
                editions = donors.for_page(visual_qa.gray(th_l), source_index[k]) if donors else []
                registration_masks.extend(valid for _, valid in editions)
                reference_cache = [caption_layers.unlettered(d, valid, detected(d))
                                   for d, valid in editions]
            return reference_cache

        # Vision mode uses alternate prints only for confirmed texture losses.
        # Unrestricted donor filling can introduce a second edition's lettering.
        dn = donors.for_page(cv2.cvtColor(th_l, cv2.COLOR_BGR2GRAY), source_index[k]) if donors and not detector else None
        proof = visual_qa.Reference(th_l.shape[:2]) if a.verify else None
        res, en_all, en_valid, full, lstats, sregions = transplant_page(
            th_l, items, dbg, local=not a.no_local_align,
            stray=not a.no_stray, page=k,
            words=[words[i] for i, *_ in prep[k]] if words else None,
            sr_everywhere=regular, tone=regular and not a.no_tone, curve=not a.no_curve,
            src_words=None if a.no_words else src_found.get(source_pages[k]),
            exclude=[None if src_end else plates.get(i) for i, *_ in prep[k]], rebuild=not a.no_rebuild,
            donors=dn, sfx_masks=sfx_masks, proof=proof, keep_sfx=a.keep_sfx, suppressed=suppressed.get(k),
            notice_sources=notice_sources, master_pass=(references, master_records) if detector else None)
        if detector:
            src = visual_qa.gray(th_l)
            if sfx_masks is not None and words:
                restore_sound_rims(res, th_l, cv2.cvtColor(en_sfx, cv2.COLOR_GRAY2BGR),
                                   src_found[source_pages[k]], en_src_boxes(page_words, affines))
            if sfx_masks is None:
                en_sfx = proof.ref
            gray = visual_qa.gray(res)
            if sfx_masks is not None:
                comic_vision.restore_effect_contours(gray, src, effect_lines.get(k, []),
                                                     src_found[source_pages[k]], [line[1] for line in proof.lines])
            detections = [detected(view) for view in (src, gray, en_sfx)]
            protected = (proof.flags & 5) != 1
            if sfx_masks is not None:
                protected |= core
            def enhanced_guide():
                return np.minimum.reduce([
                    visual_qa.gray(warp_lettering(en, up, warp, scale, src.shape[::-1]))
                    for en, up, warp, _, scale, _ in items])
            info = comic_vision.compose(src, en_sfx, gray, [line[1] for line in proof.lines],
                                        protected, detections, references, sys.modules[__name__],
                                        enhanced_guide if sr else None, proof=proof)
            import caption_layers
            info["master"] = master_records
            info["recovered_type"] = caption_layers.finish_type(
                gray, proof.ref, proof.lines, ((proof.flags & 7) == 1) & ~protected)
            import print_recovery

            def registered_prints():
                return [(d, safe, valid) for (d, safe), valid in zip(references(), registration_masks)]

            recovered, info["recovery"] = print_recovery.recover(
                src, proof.ref, gray, proof.lines, ((proof.flags & 7) == 1) & ~protected,
                registered_prints, sys.modules[__name__])
            proof.mark_reference_art(recovered)
            info["removed_annotations"].extend(comic_vision.edge_fragments(
                src, en_sfx, gray, [line[1] for line in proof.lines], effect_lines.get(k, []),
                suppressed.get(k, [])))
            for pair in info["removed_annotations"]:
                x, y, u, v = pair["box"]
                # A later lettering repair must not paste the suppressed label back.
                proof.flags[y:v, x:u] |= 2
            if k in effect_lines:
                import caption_layers
                info["redraws"] = caption_layers.prefer_redraws(
                    src, en_sfx, gray, effect_lines[k], suppressed[k], text_src | sfx_masks[3],
                    [line[1] for line in proof.lines])
            allowed = ((proof.flags & 7) == 1) & ~protected
            for *_, sl, inside in effect_lines.get(k, []):
                allowed[sl][inside] = False
            for redraw in info.get("redraws", []):
                if redraw["decision"] == "english":
                    x, y, u, v = redraw["box"]
                    allowed[y:v, x:u] = False
            if k in effect_lines:
                import print_details
                import print_mosaic
                import margin_repair
                proof.lines[:] = margin_repair.tidy_lines(proof.lines, proof.ref)
                proof.lines[:], drawn = margin_repair.drawn_letters(proof.ref, proof.lines, registered_prints)
                suppressed[k].extend(margin_repair.repeated_labels(proof.lines, suppressed[k]))
                hard = margin_repair.fixed_effects(
                    gray.shape, core, effect_lines[k], suppressed[k], info.get("redraws", []))
                hard |= margin_repair.end_plate(gray.shape, src_found[source_pages[k]])
                dialogue_lines = margin_repair.spoken(proof.lines, suppressed[k])
                missed = margin_repair.unread(proof.ref, dialogue_lines,
                    margin_repair.glyph_reader(typesetter) if typesetter else margin_repair.read_row)
                info["unread_lines"] = [dict(text=t, box=list(b)) for t, b, *_ in missed]
                proof.lines.extend(line for line in missed if line[0])
                dialogue_lines += missed
                zone = print_mosaic.lettering_zone(proof.ref, dialogue_lines)
                released, stale = margin_repair.release(
                    src, proof.ref, gray, allowed, (proof.flags & 5) == 1, dialogue_lines, text_src,
                    hard, suppressed[k], zone, margin_repair.printed_effects(core, effect_lines[k]),
                    detections[0])
                stale |= drawn & allowed
                allowed |= released
                proof.flags[released] &= 0xFD
                proof.reopened = released
                proof.mark_reference_art(margin_repair.mend_letters(
                    proof.ref, gray, allowed, dialogue_lines, zone))
                info["released_margin"] = int(released.sum())
                page_art = margin_repair.without_labels(src, proof.ref, suppressed[k], zone, text_src)
                bare = caption_layers.unlettered(src, np.ones_like(allowed), detections[0])[1]
                restored, info["print_mosaic"] = print_mosaic.restore(
                    src, page_art, gray, allowed, dialogue_lines, bare, registered_prints,
                    match_caption_print, stale)
                proof.mark_reference_art(restored)
                known_art = restored
                restored, info["print_details"] = print_details.exposed_print(
                    src, proof.ref, gray, allowed & ~restored, proof.lines, src_found[source_pages[k]], sys.modules[__name__], registered_prints)
                proof.mark_reference_art(restored)
                proof.mark_reference_art(margin_repair.even_screens(
                    src, page_art, gray, allowed, zone, known_art | restored, sys.modules[__name__]))
                proof.mark_reference_art(margin_repair.plain_areas(
                    src, page_art, gray, allowed, zone, text_src))
                proof.mark_reference_art(margin_repair.straight_rules(
                    src, proof.ref, gray, allowed & ~zone, text_src))
                import title_logo
                credits = [line for line in dialogue_lines
                           if title_logo.CREDIT.search(line[0]) or " " in line[0].strip()]
                renamed, info["title_logo"] = title_logo.replace(
                    src, proof.ref, gray, en_src_boxes(page_words, affines), registered_prints(),
                    (proof.flags & 1) == 1, print_mosaic.lettering_zone(proof.ref, credits),
                    sys.modules[__name__])
                if renamed.any():
                    allowed |= renamed
                    proof.flags[renamed] &= 0xFD
                    proof.reopened |= renamed
                    proof.mark_reference_art(renamed)
            info["outlined_extensions"] = caption_layers.outlined_extensions(
                src, proof.ref, gray, proof.lines, allowed)
            for part in info["outlined_extensions"]:
                x, y, u, v = part["box"]
                allowed[y:v, x:u] = False
                proof.mark_reference_art(np.s_[y:v, x:u])
            # Restore the frame before signing overlapping vector line crops.
            # The SFX, redraw and recovered extension masks already apply here.
            if donors:
                frames = print_recovery.balloon_frames(
                    src, proof.ref, gray, proof.lines, allowed, registered_prints)
                proof.mark_reference_art(frames)
                info["recovery"]["balloon_frames"] = int(frames.sum())
            if k in effect_lines:
                known = len(effect_lines[k])
                info["reverse_effects"] = reverse_effect.restore(
                    src, proof.ref, gray, proof.lines, src_found[source_pages[k]], text_src,
                    effect_lines[k], suppressed[k], _likely_english_dialogue)
                for *_, sl, inside in effect_lines[k][known:]:
                    probe = reverse_effect.edge_probe(src[sl], proof.ref[sl], inside)
                    effect_probes.setdefault(k, []).append((sl, probe))
                    proof.flags[sl][inside] |= 2
                    allowed[sl][inside] = False
                import print_details
                known = len(effect_lines[k])
                info["vertical_redraws"] = print_details.vertical_redraws(
                    src, proof.ref, gray, src_found[source_pages[k]], proof.lines, effect_lines[k])
                for *_, sl, inside in effect_lines[k][known:]:
                    proof.flags[sl][inside] |= 2
                    allowed[sl][inside] = False
            if k in effect_lines:
                import page_audit
                hard = margin_repair.fixed_effects(
                    gray.shape, core, effect_lines[k], suppressed[k], info.get("redraws", []))
                hard |= margin_repair.end_plate(gray.shape, src_found[source_pages[k]])
                if info["title_logo"]:
                    hard &= ~renamed
                blocks = margin_repair.text_blocks(text_src, detections[0])
                counted = (proof.flags & 5) == 1
                signed = [(part["box"], gray[part["box"][1]:part["box"][3], part["box"][0]:part["box"][2]].copy())
                          for part in info["outlined_extensions"]]
                mended, info["mended"] = page_audit.mend(
                    src, proof.ref, gray, registered_prints(), hard, counted, blocks, zone,
                    match_caption_print, text_src=text_src, effects=effect_lines[k])
                mended |= page_audit.even_tone(
                    src, proof.ref, gray, registered_prints(), hard, counted, zone, match_caption_print)
                standing, required = page_audit.lines_zone(proof.ref, gray, dialogue_lines)
                mended |= page_audit.mend_type(src, proof.ref, gray, hard, counted, standing)
                cleaned = page_audit.faint_traces(src, gray)
                cleaned |= page_audit.beyond_english(gray, text_src, (proof.flags & 1) == 1)
                cleaned |= page_audit.cut_slivers(src, proof.ref, gray)
                for (x, y, u, v), print_ in signed:
                    gray[y:v, x:u] = print_
                proof.reopened |= mended | cleaned
                proof.mark_reference_art(mended)
            if typesetter is not None and not a.keep_scan:
                info["scan_contours"] = []
                import second_reader
                info["vector_type"] = typesetter.apply(
                    proof.ref, gray, proof.lines, allowed, contours=info["scan_contours"],
                    reader=second_reader.check if second_reader.available() else None)
                fits = sum(row["accepted"] for row in info["vector_type"])
                info["lettering_coverage"] = dict(attempts=len(info["vector_type"]), fits=fits,
                                                  contours=len(info["scan_contours"]))
                info["lettering_coverage"]["unresolved"] = [
                    dict(text=r["text"], box=r["box"], reason=r.get("reason", "unconfirmed components"))
                    for r in info["vector_type"]
                    if not r["accepted"] or r.get("unfitted_components") != 0 or r.get("partial")
                    or r.get("unconfirmed_characters")]
                if not fits and len(info["vector_type"]) >= 10:
                    info.setdefault("warnings", []).append(dict(check="no fitted lettering", attempts=len(info["vector_type"])))
                proof.preserve_typesetting(info["vector_type"])
                proof.cleared.extend(tuple(b) for r in info["vector_type"] for b in r.get("cleared", ()))
                info["scan_captions"] = vector_type.scan_captions(
                    proof.ref, gray, proof.lines, allowed, info["vector_type"])
                for row in info["vector_type"] + info["scan_captions"]:
                    if row.get("accepted", True) or "scan_edges" in row:
                        x, y, u, v = row["box"]
                        allowed[y:v, x:u] = False
            info["outlined_titles"] = caption_layers.outlined_titles(
                src, proof.ref, gray, proof.lines, allowed)
            for part in info["outlined_titles"]:
                x, y, u, v = part["box"]
                proof.mark_reference_art(np.s_[y:v, x:u])
            if k in effect_lines:
                left = page_audit.issues(src, proof.ref, gray, hard, counted, blocks, letters=required,
                                         text_src=text_src, effects=effect_lines[k])
                info["page_audit"] = left[:20]
            edits = gray != visual_qa.gray(res)
            res[edits] = gray[edits, None]
            # Grayscale conversion can change an apparently monochrome JPEG
            # by one channel level. Keep the verified source bytes verbatim.
            for token, *_, sl, inside in effect_lines.get(k, []):
                if token == "reverse-drawing":
                    res[sl][inside] = th_l[sl][inside]
            vision_data[k] = (info, _pack_img(en_sfx))
        if a.replace_english and k == len(plan) - 1:
            badge = source_badge(cv2.cvtColor(th, cv2.COLOR_BGR2GRAY))
            if badge is not None:
                printed, conflict, footer_effects[k], dialogue = printed_footer(
                    badge, src_found.get(source_pages[k], []),
                    [words[i] + lens_words.punctuation.get(en_pages[i], [])
                     for i, *_ in prep[k]] if words else [],
                    [Wf for _, _, Wf, *_ in prep[k]])
                if conflict:
                    badge_conflicts.add(k)
                    print(f"page {k:03d}: source badge overlaps English lettering")
                else:
                    badges[k] = printed
                    keep = footer_masks[k] = footer_context(
                        th_l, res, printed, dialogue, src_found.get(source_pages[k], []))
                    res[keep] = th[keep]
                    if proof is not None:
                        proof.flags[keep] |= 2
        if proof is not None:
            proof.freeze(full)
            proofs[k] = proof
        if k == len(plan) - 1 and src_found.get(source_pages[k]):
            end_fill[k] = fill_src_end(res, cv2.cvtColor(th_l, cv2.COLOR_BGR2GRAY), src_found[source_pages[k]], dn)
            if end_fill[k]:
                print(f"source end plate: {len(end_fill[k])} on page {k:03d}, filled from another edition")
            elif strict and not a.keep_sfx and not a.replace_english and plates.get(last):
                end_fill[k] = clear_paper_footer(res, th_l, src_found[source_pages[k]])
            elif a.keep_sfx and a.src_lang == "pt":
                filled = None
                if detector and donors:
                    import print_details
                    pattern = re.compile(r"^\s*continua[.!…\s]*$", re.I)
                    footer = [w for w in src_found[source_pages[k]] if w["y"] > .82*len(src)
                              and pattern.match(w["text"])]
                    boxes = end_plate(th_l, footer, pattern)
                    if len(boxes) == 1:
                        x, y, w, h = map(int, boxes[0])
                        box = (max(0,x), max(0,y), min(src.shape[1],x+w), min(len(src),y+h))
                        x,y,u,v = box
                        if not any(l < u and r > x and t < v and b > y for _,(l,t,r,b),_,_ in proof.lines):
                            patch = print_details.clean_footer(src, box, registered_prints())
                            if patch is not None:
                                res[y:v,x:u] = patch[...,None]
                                filled = [box]
                                info["donor_footer"] = dict(box=box, digest=hashlib.sha256(patch.tobytes()).hexdigest())
                if filled is None:
                    filled = fill_portuguese_end(res, th_l, src_found[source_pages[k]], en_all,
                                                 en_valid, footer_print)
                if filled is None:
                    unresolved_end.add(k)
                else:
                    end_fill[k] = filled
        if lstats:
            shift = max(s for s, _, _ in lstats)
            ku, tt = sum(u for _, u, _ in lstats), sum(t for _, _, t in lstats)
            print(f"local align: page {k:03d}, max shift {shift:.1f} px, {ku}/{tt} tiles used")
        if sregions:
            print(f"sr regions: page {k:03d}, {sregions[0]} of {sregions[1]} use the model")
        if not a.no_lens:
            results[k] = (_pack_img(en_all), _pack_img(en_valid))
        del items, en_all, en_valid
        # the page's inputs are done with: only the English page indices are read later
        prep[k] = [(i, None, None, None, None, None) for i, *_ in prep[k]]
        write_page(out / f"{k:03d}.png", res)
        del source_images[k]
        if page_B > 0:
            g = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
            outside = full == 0 if full is not None else np.ones(g.shape, bool)
            # Only solid areas clearly darker than the black point count: 1-2 px specks below B are
            # JPEG noise and line edges around the flat black fill, which clipping cannot harm.
            dark = ((cv2.GaussianBlur(g, (5, 5), 0) < page_B - 6) & outside).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            return int(np.count_nonzero(dark)), int(np.count_nonzero(outside))
        return 0, 0

    # pages side by side (OpenCV, numpy and torch release the GIL)
    if split and states and len(kept) < len(order):
        sizes = {k: source_images[k].size for k in order if k not in kept}
        wide = wide_pages(sizes)

        def make_pages(claims):
            # A double page takes longest. Begun last, it would keep everybody waiting.
            for k in turns(claims, sorted(sizes, key=lambda k: -sizes[k]), wide):
                page_state(k)
                for values in page_values.values():
                    values.pop(k, None)  # Its state is on the disk.
                tidy()

        sys.stdout.flush()
        made = {out / f"{k:03d}.png": states.path(k) for k in sizes}
        numbers, named = {out / f"{k:03d}.png": k for k in sizes}, {}

        def look_ahead(files):
            for file in files:
                k = numbers[file]
                named[k] = states.labels(k), [i for i, *_ in prep[k]]
            announce(out, named, whole=False, unsure=(order[0], order[-1]))
            if LENS_CACHE and not a.no_lens:
                read_ahead(files)

        with Ahead(look_ahead, made, lambda p: made[p].exists()) as ahead:
            share_pages(make_pages, min(a.workers, len(sizes)), out, {
                "upscale": lambda *args: upscale_one(*args), "detect": lambda view: detector.page(view),
                "inpainting": inpainting, "inpaint": inpaint, "upscale lettering": upscale_lettering}, ahead)
        # From here on they are finished pages of an earlier run. A missing one is made up below.
        kept.update((k, state) for k in order if k not in kept and (state := states.load(k)) is not None)
    counts = [page_state(k) for k in order[:2]]
    with ThreadPoolExecutor(max_workers=PAGE_WORKERS) as ex:
        counts += list(ex.map(page_state, order[2:]))
    if split and states:
        announce(out, {k: (sorted({s[-1] for s in suppressed.get(k, ())}), [i for i, *_ in prep[k]]) for k in order},
                 unsure=(order[0], order[-1]))
    clip_num, clip_den = sum(c for c, _ in counts), sum(d for _, d in counts)

    clip = 100.0 * clip_num / clip_den if clip_den else 0.0
    print(f"black clip: {clip:.2f}% of non-lettering pixels are solid areas darker than the black point")
    if clip > 0.5:
        print(f"WARNING: black point {B} may crush shadow detail: {clip:.2f}% of non-lettering pixels "
              f"({clip_num} px) are solid areas darker than it")

    verified = True
    if not a.no_lens and results:
        files = {str(out / f"{k:03d}.png"): k for k in results}
        latin = None
        if latin_src and src_lines is not None:
            found = src_found
            latin = {}
            for f, k in files.items():
                en_blob = "|".join(norm_text(w["text"]) for i, *_ in prep[k] for w in (words or {}).get(i, []))
                latin[f] = (found.get(source_pages[k], []), en_blob)
            for f, k in files.items() if latin is not None else ():
                en_valid = _unpack_img(results[k][1])
                if en_valid.all():
                    continue
                img = cv2.imread(f)
                if boxes := clear_beyond(img, en_valid, src_found.get(source_pages[k], []), effect_lines.get(k, [])):
                    print(f"page {k:03d}: cleared {len(boxes)} source line(s) past the English page")
                    if k in proofs:
                        proofs[k].allow_boxes(boxes, beyond=True)
                    write_page(f, img)
        residue = lens_residue(list(files), latin)
        if latin is not None:
            for f in residue:
                if not residue[f]:
                    continue
                img = cv2.imread(f)
                res_k = tuple(map(_unpack_img, results[files[f]]))
                residue[f] = [b for b in residue[f] if not shared_art(img, *res_k, b)]
        for f, boxes in residue.items():
            if files[f] in badges:
                boxes = [b for b in boxes if not badge_contains(badges[files[f]], b)]
            # Do not exempt the broad source-effect mask here. It contains speech and
            # other uncertain regions used during compositing. Only the later exact
            # pixel/effect check may retain a source label. Letting a final OCR residue
            # reach patch_residue is what repairs stylized Portuguese dialogue that the
            # initial source OCR missed.
            ef = end_fill.get(files[f], [])
            boxes = [b for b in boxes if not any(x0 <= b["x"] + b["w"] / 2 < x1 and y0 <= b["y"] + b["h"] / 2 < y1
                                                 for x0, y0, x1, y1 in ef)]
            # A retained Portuguese effect can be read again by the final OCR
            # pass. Preserve it only when its exact source pixels are still
            # intact and its box matches a classified effect label. This is a
            # narrow ownership check, unlike the broad source-effect mask,
            # so missed dialogue still reaches the donor patch.
            labels = effect_lines.get(files[f], [])
            if boxes and labels:
                source = cv2.LUT(read(source_pages[files[f]]), levels_lut(page_black.get(files[f], B)))
                retained = retained_reads(boxes, labels, source, read(f))
                boxes = [b for b in boxes if id(b) not in retained]
            if boxes:
                k = files[f]
                print(f"page {k:03d}: patching {len(boxes)} leftover source line(s): "
                      + ", ".join(b["text"][:20] for b in boxes))
                # This OCR pass runs after compositing and therefore can find
                # source text that was absent from the original editable mask.
                # Record the exact boxes before verification so removing that
                # text is checked as lettering work, never mistaken for an art
                # change that forces a held-page fallback.
                if k in proofs:
                    proofs[k].allow_boxes([(b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
                                      for b in boxes])
                img = cv2.imread(f)
                patch_residue(img, *map(_unpack_img, results[k]), boxes, labels=labels)
                if k in badges:
                    keep = footer_masks[k]
                    img[keep] = read(source_pages[k])[keep]
                write_page(f, img)
        if a.verify:
            reports, final_reads = dict(shared_titles), {}
            one_at_a_time = threading.Lock()

            def check_page(f, k):
                img = read(f)
                raw_source = read(source_pages[k])
                source = cv2.LUT(raw_source, levels_lut(page_black.get(k, B)))
                # A mocked or future no-op compositor may return the untouched source. In
                # that case its pixels are the correct visual reference, including the
                # source's original black point.
                inspect_source = raw_source if np.array_equal(img, raw_source) else source
                g_src = visual_qa.gray(inspect_source)
                reports[k] = proofs.pop(k).inspect(g_src, img,
                                                   end_fill.get(k, []))
                if k in vision_data:
                    info, packed = vision_data.pop(k)
                    g_img = visual_qa.gray(img)
                    line_boxes = [line["box"] for line in reports[k]["lines"]]
                    issues, warnings = visual_qa.audit_print(
                        g_src, _unpack_img(packed), g_img,
                        line_boxes,
                        (lambda s=raw_source, i=source_index[k]: donors.for_page(visual_qa.gray(s), i))
                        if donors else None)
                    import print_audit
                    with one_at_a_time:  # It runs on the graphics card.
                        learned = print_audit.inspect(g_src, g_img,
                                                      line_boxes, detector.device)
                    reports[k]["comic_vision"] = dict(info, warnings=warnings + learned + info.get("warnings", []))
                    reports[k]["failures"].extend(issues)
                    reports[k]["failures"].extend(
                        dict(checks=["differs from English"], box=spot["box"], weight=spot["weight"])
                        for spot in info.get("page_audit", []) if spot["weight"] > 15000)
                    if "donor_footer" in info:
                        x,y,u,v = info["donor_footer"]["box"]
                        if hashlib.sha256(visual_qa.gray(img[y:v,x:u]).tobytes()).hexdigest() != info["donor_footer"]["digest"]:
                            reports[k]["failures"].append({"checks": ["damaged donor footer"]})
                    for redraw in info.get("redraws", []):
                        if redraw["decision"] == "english":
                            x,y,u,v = redraw["box"]
                            patch = visual_qa.gray(img[y:v,x:u])
                            if hashlib.sha256(patch.tobytes()).hexdigest() != redraw["digest"]:
                                reports[k]["failures"].append(dict(checks=["damaged English redraw"],
                                                                  box=redraw["box"]))
                if a.replace_english and not end_fill.get(k):
                    visual_qa.restore_source_screen(raw_source, img, reports[k],
                                                    src_found.get(source_pages[k], []))
                if k in unresolved_end:
                    reports[k]["failures"].append({"checks": ["unresolved source end plate"]})
                if k in badge_conflicts:
                    reports[k]["failures"].append({"checks": ["source badge conflict"]})
                elif k in badges:
                    badge = footer_masks[k]
                    intact = np.array_equal(img[badge], raw_source[badge])
                    reports[k]["source_badge_intact"] = intact
                    reports[k]["source_footer_pixels"] = int(badge.sum())
                    reports[k]["source_effects_at_footer"] = footer_effects[k]
                    if not intact:
                        reports[k]["failures"].append({"checks": ["source badge damaged"]})
                if reports[k]["repairs"]:
                    write_page(f, img)

            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                list(ex.map(check_page, files, files.values()))
            if (not words_complete or len(src_found) != len(files) or
                    (latin_src and not words) or residue.keys() != files.keys()):
                remaining, ignored = None, 0
            else:
                remaining, ignored = verify_pages(files, latin=latin, results=results, reads=final_reads)
                if remaining is not None and effect_lines:
                    # Recheck after repairs. The broad mask used to protect art during
                    # patching includes speech and must never exempt it from verification.
                    for f, k in files.items():
                        hits = [r for r in remaining if r["page"] == k]
                        if not suppressed.get(k) and not effect_lines.get(k):
                            continue
                        source = cv2.LUT(read(source_pages[k]), levels_lut(page_black.get(k, B)))
                        output = read(f)
                        reports[k]["checked_effect_boxes"] = len(effect_lines[k])
                        reports[k]["suppressed_labels"] = sorted({s[-1] for s in suppressed[k]})
                        damage = damaged_effects(effect_lines[k], source, output)
                        if k in effect_probes:
                            clipped = reverse_effect.clipped_pixels(effect_probes[k], output)
                            reports[k]["clipped_effect_pixels"] = clipped
                            if clipped:
                                reports[k]["failures"].append({"checks": ["clipped sound effect"], "pixels": clipped})
                        if damage:
                            reports[k]["failures"].append({"checks": ["damaged sound effect"], "labels": damage})
                        duplicates = duplicate_effects(suppressed[k], final_reads.get(f, []), source, output)
                        if duplicates:
                            reports[k]["failures"].append({"checks": ["duplicate sound effect"], "labels": duplicates})
                        retained = retained_reads(hits, effect_lines[k], source, output)
                        for hit in hits:
                            if id(hit) in retained:
                                reports[k].setdefault("retained_effects", []).append(hit)
                                remaining.remove(hit)
                if a.replace_english and remaining:
                    remaining = [r for r in remaining if not badge_contains(badges.get(r["page"]), r)]
                for f, reads in final_reads.items():
                    k = files[f]
                    visual_qa.compare_reads(reports[k], reads)
                    if a.keep_sfx and a.src_lang == "pt" and k in sfx_heights:
                        height = sfx_heights[k]
                        if uncertain_small_print(reports[k], height, strict=True):
                            reports[k]["failures"].append({"checks": ["unverified small print"]})
                # A source line that survives the final residue pass means the donor
                # lettering was not aligned well enough to make a safe hybrid.  Do
                # not leave that page in the output with untranslated source text.
                # The report retains the failed labels and their page indices.
                if remaining:
                    by_page = {}
                    for item in remaining:
                        by_page.setdefault(item["page"], []).append(item["text"])
                    for k, texts in by_page.items():
                        reports[k].setdefault("failures", []).append({
                            "checks": ["unresolved source text"],
                            "labels": sorted(set(texts)),
                        })
            plan, remaining, verified = finish_verification(
                out, plan, en_pages, th_pages, reports, remaining, strict=strict)
            if remaining is None:
                print("verify: Lens pass failed, results unknown")
            else:
                pages = len({r["page"] for r in remaining})
                print(f"verify: {len(remaining)} source line(s) remain on {pages} page(s)")
                for r in remaining:
                    print(f'verify: page {r["page"]:03d}: "{r["text"]}" at '
                          f'{r["x"]},{r["y"]},{r["w"]},{r["h"]}')
                print(f"verify: ignored {ignored} tiny detection(s)")
    print(f"wrote {len(plan)} pages to {out}")
    if detector and not split:
        print(f"comic vision: {detector.inferred} views on {detector.device} in "
              f"{detector.seconds:.2f}s, {detector.hits} cache hits")
    if sr and not split:
        print(f"sr: {sr.name} on {'cuda' if sr.cuda else 'cpu'}: {sr_stats['time']:.1f}s of upscaling "
              f"for {sum(len(v) for v in prep.values())} pages, peak {sr_stats['peak'] / 2**20:.0f} MiB VRAM")
    return plan if verified else None


if __name__ == "__main__":
    if main() is None:
        sys.exit("verification failed")
