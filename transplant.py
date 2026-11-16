#!/usr/bin/env python3
"""Transplant English lettering from a low-res MANGA Plus scan onto the high-res Thai scan.

Usage: transplant.py EN_CHAPTER_DIR TH_CHAPTER_DIR OUT_DIR [--debug]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
WORK_W = 900  # width used for feature matching


def list_pages(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)


def read(p):
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"cannot read {p}")
    return im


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


def text_mask_small(a, en, W, debug=False):
    """Lettering difference mask at EN resolution, in TH-small coordinates."""
    h, w = a.shape
    b = cv2.warpAffine(cv2.cvtColor(en, cv2.COLOR_BGR2GRAY), W, (w, h),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    valid = cv2.warpAffine(np.full(en.shape[:2], 255, np.uint8), W, (w, h),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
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
    return keep


def clean_lettering(patch):
    """Sharpen upscaled lettering: unsharp mask + push near-white to white, near-black to black."""
    blur = cv2.GaussianBlur(patch, (0, 0), 2.0)
    sharp = cv2.addWeighted(patch, 1.8, blur, -0.8, 0)
    lut = np.clip((np.arange(256) - 30) * 255.0 / (225 - 30), 0, 255).astype(np.uint8)
    return cv2.LUT(sharp, lut)


def transplant_page(th, en_items, debug=None):
    """Composite the English lettering onto an already level-fixed Thai page.

    en_items: (en, Wf, Ws, S, a) per English page, refined by main."""
    out = th.copy()
    H, Wd = th.shape[:2]
    full = np.zeros((H, Wd), np.uint8)
    en_all = th.copy()
    en_valid = np.zeros((H, Wd), np.uint8)
    for en, Wf, Ws, S, a in en_items:
        ms = text_mask_small(a, en, Ws)
        mask = cv2.resize(ms, (Wd, H), interpolation=cv2.INTER_LINEAR)
        en_w = cv2.warpAffine(en, Wf, (Wd, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                              borderValue=(255, 255, 255))
        en_c = clean_lettering(en_w)
        v = cv2.warpAffine(np.full(en.shape[:2], 255, np.uint8), Wf, (Wd, H),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        en_all[v > 0] = en_c[v > 0]
        en_valid |= v
        alpha = cv2.GaussianBlur(mask, (0, 0), 1.5 / S).astype(np.float32)[..., None] / 255
        out = (out * (1 - alpha) + en_c * alpha).astype(np.uint8)
        full = np.maximum(full, mask)
    if debug is not None:
        dbg = th.copy()
        sel = full > 127
        dbg[sel] = (dbg[sel] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        cv2.imwrite(str(debug), dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out, en_all, en_valid, full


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
    ap.add_argument("--black", type=int, metavar="N", help="Thai black point for the levels fix (default: measured)")
    ap.add_argument("--no-black-fix", action="store_true", help="leave Thai black levels untouched")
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
            by_th.setdefault(k, []).append((en_feats[i].img, M))

    results = {}
    prep = {}  # th page index -> [(en, Wf, Ws, S, a)]
    for k, items in by_th.items():
        th = th_feats[k].img
        prep[k] = [(en, *refine(th, en, M)) for en, M in items]

    samples = [black_samples(it[4], it[0], it[2]) for k in sorted(prep) for it in prep[k]]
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
    for k, p in enumerate(th_pages):
        th = th_feats[k].img
        th_l = cv2.LUT(th, lut)
        dbg = out / f"debug_{k:03d}.jpg" if a.debug else None
        full = None
        if k in prep:
            items = [(en, Wf, Ws, S, cv2.LUT(asc, lut)) for en, Wf, Ws, S, asc in prep[k]]
            res, en_all, en_valid, full = transplant_page(th_l, items, dbg)
            results[k] = (en_all, en_valid)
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
    print(f"wrote {len(th_pages)} pages to {out}")


if __name__ == "__main__":
    main()
