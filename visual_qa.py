"""Full-resolution checks against the unprocessed English warp and levelled source."""
import difflib
import re

import cv2
import numpy as np


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def grow(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)) > 0


def line_box(rect, scale, shape):
    """Padded crop plus the actual rotated line, in output coordinates."""
    points = cv2.boxPoints(rect) / scale
    height = min(rect[1]) / scale
    pad = max(5, int(height * .35))
    x, y, w, h = cv2.boundingRect(points)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(shape[1], x + w + pad), min(shape[0], y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1), np.rint(points - (x0, y0)).astype(np.int32), height


def glyphs(ref, polygon, height):
    """Isolate complete dark letters on light paper or surrounded by a white keyline."""
    line = np.zeros_like(ref)
    cv2.fillConvexPoly(line, polygon, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref < 128).astype(np.uint8))
    x, y, w, h, area = stats.T
    inside = np.bincount(labels[line > 0], minlength=n)
    ok = (inside >= .68 * area) & (x > 0) & (y > 0)
    ok &= (x + w < ref.shape[1]) & (y + h < ref.shape[0])
    ok &= (area >= max(4, .004 * height ** 2)) & (np.maximum(w, h) <= 1.6 * height)
    ok[0] = False
    # The surrounding paper must be light. Reject hatching and texture fragments.
    rim = grow(ok[labels], 1) & (labels == 0)
    if not rim.any() or (ref[rim] > 155).mean() < .72:
        return None
    ink = ok[labels]
    if ink.sum() < max(18, .05 * height ** 2):
        return None
    return ink, labels, np.flatnonzero(ok), area


def joined(ref, out, ink):
    # Hysteresis avoids counting a single threshold crossing on antialiased edges.
    _, before = cv2.connectedComponents((ref < 155).astype(np.uint8))
    n, after = cv2.connectedComponents((out < 112).astype(np.uint8))
    overlap = ink & (after > 0) & (ref < 110)
    pairs, count = np.unique(before[overlap].astype(np.int64) * n + after[overlap], return_counts=True)
    return int(np.sum(np.bincount(pairs[count >= 6] % n) > 1))


def lost_counters(ink, out):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=4)
    x, y, w, h, area = stats.T
    holes = (area >= 6) & (x > 0) & (y > 0) & (x + w < ink.shape[1]) & (y + h < ink.shape[0])
    holes[0] = False
    left = np.bincount(labels[out > 130], minlength=n)
    return int(np.sum(holes & (left < .18 * area)))


def lettering(ref, out, sample, height):
    """Compare the same pixels at the output scale. Return failures and measurements."""
    ink, labels, ids, area = sample
    near = grow(ink, 1) & ((labels == 0) | ink)
    core = ink & (ref < 100)
    lost = np.bincount(labels[core & (out > 180)], minlength=len(area))
    missing = int(np.sum(lost[ids] > .48 * area[ids]))
    weight = float((255 - out[near]).sum()) / max(1, int((255 - ref[near]).sum()))
    def strength(img):
        dx, dy = [cv2.Sobel(img, cv2.CV_32F, i, 1-i) for i in (0, 1)]
        return float(cv2.magnitude(dx, dy)[near].mean())
    sharpness = strength(out) / max(1., strength(ref))
    merged = joined(ref, out, ink)
    closed = lost_counters(ink, out)
    # Outline coverage just outside the antialiasing band. Use a second, outer
    # ring for overprinting, where English already shows the underlying art.
    middle = grow(ink, max(3, round(.11 * height))) & ~near
    white = middle & (ref > 220)
    outer = grow(ink, max(5, round(.19 * height))) & ~near
    dark = outer & (ref < 155) & ~ink
    missing_white = float((out[white] < 155).mean()) if white.sum() >= 32 else 0.
    excess_white = float((out[dark] > 225).mean()) if dark.sum() >= 50 else 0.
    metrics = dict(glyph_components=len(ids), merged=merged, missing=missing, closed=closed,
                   weight=round(weight, 3), sharpness=round(sharpness, 3),
                   outline_loss=round(missing_white, 3), outline_gain=round(excess_white, 3))
    failures = [name for name, bad in (
        ('merged', merged), ('missing_ink', missing), ('closed_counter', closed),
        ('stroke_weight', not .78 <= weight <= 1.24), ('blur', sharpness < .68),
        ('outline_loss', missing_white > .24), ('outline_gain', excess_white > .78)) if bad]
    return failures, metrics


def read_matches(expected, box, reads):
    """Allow Lens to split or combine lines, but don't credit text across the page."""
    x0, y0, x1, y1 = box
    def normalize(s):
        return re.sub(r"[^a-z0-9!?]", "", s.lower())
    nearby = [r for r in reads if r['x'] < x1 and r['x'] + r['w'] > x0
              and r['y'] < y1 and r['y'] + r['h'] > y0]
    target = normalize(expected)
    if len(target) < 3:
        return True
    candidates = [normalize(r['text']) for r in sorted(nearby, key=lambda r: r['x'])]
    return target in ''.join(candidates) or any(
        difflib.SequenceMatcher(None, target, text).ratio() >= .88 for text in candidates)


def artwork(source, out, ref, editable, valid, excluded):
    """Find violated keep-outs and local shifts or blurring in shared artwork."""
    issues = []
    delta = cv2.absdiff(source, out)
    # The paste can feather beyond its mask. End-plate exclusions are strict.
    changed = (delta > 48) & (excluded | ~grow(editable, 12))
    if changed.any():
        _, _, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8))
        for x, y, w, h, area in stats[1:]:
            if area >= 24:
                issues.append(dict(check='art_changed', box=list(map(int, (x, y, x+w, y+h))),
                                   pixels=int(area)))
    # Require structure in common with English before measuring a shift. A
    # redrawn panel or a blank gutter alone cannot establish an offset.
    h, w = source.shape
    step, pad = 96, 12
    smooth = [cv2.GaussianBlur(a, (0, 0), 1.6) for a in (source, ref, out)]
    shifts = []
    tiles = 0
    for y in range(pad, h-step-pad+1, step):
        for x in range(pad, w-step-pad+1, step):
            sl = np.s_[y:y+step, x:x+step]
            if not valid[sl].all():
                continue
            a, b, c = [s[sl] for s in smooth]
            box = [x, y, x+step, y+step]
            if a.std() >= 30 and b.std() >= 30:
                tiles += 1
                if cv2.absdiff(a, b).mean() > 14:
                    search = smooth[1][y-pad:y+step+pad, x-pad:x+step+pad]
                    corr = cv2.matchTemplate(search, a, cv2.TM_CCOEFF_NORMED)
                    _, peak, _, (u, v) = cv2.minMaxLoc(corr)
                    if peak > .88 and peak - corr[pad, pad] > .18 and np.hypot(u-pad, v-pad) >= 4:
                        shifts.append(dict(check='alignment', box=box, offset=[u-pad, v-pad]))
            if delta[sl].mean() < 5 or cv2.absdiff(a, b).mean() > 10:
                continue
            # Compare high-frequency energy only where low-frequency structure
            # agrees in both originals. This avoids scoring translated ink as grain.
            detail = float(cv2.absdiff(source[sl], a).mean())
            ratio = float(cv2.absdiff(out[sl], c).mean()) / max(detail, 1.)
            if detail >= 12 and ratio < .45 and cv2.absdiff(a, c).mean() < 12:
                issues.append(dict(check='screentone', box=box, detail_ratio=round(ratio, 3)))
            elif cv2.absdiff(a, c).mean() > 23:
                issues.append(dict(check='art_structure', box=box))
    # One locally displaced patch can be an intentional edit between editions.
    if len(shifts) >= max(2, .06 * tiles):
        issues.extend(shifts)
    return issues, dict(alignment_tiles=tiles, displaced_tiles=len(shifts))


class Reference:
    """One output page. Freeze after compositing so chapter memory stays bounded."""

    def __init__(self, shape):
        self.ref = np.full(shape, 255, np.uint8)
        self.flags = np.zeros(shape, np.uint8)
        self.lines = []

    def add(self, original, valid, lines, scale, protected=None, excluded=None):
        use = valid > 0
        self.ref[use] = original[use]
        self.flags[use] |= 1
        if protected is not None:
            self.flags[protected] |= 2
        if excluded is not None:
            self.flags[excluded] |= 4
        for text, rect in lines:
            item = line_box(rect, scale, original.shape)
            if item is not None:
                self.lines.append((text, *item))

    def freeze(self, mask):
        self.flags[mask > 0] |= 8
        self.ref, self.flags = [cv2.imencode('.png', a, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
                                for a in (self.ref, self.flags)]

    def inspect(self, source, image, fills=()):
        """Try a milder contrast curve, then native coverage. Re-test all overlapping lines."""
        ref, flags = [cv2.imdecode(a, cv2.IMREAD_GRAYSCALE) for a in (self.ref, self.flags)]
        valid = flags & 1 != 0
        protected = flags & 6 != 0
        editable = flags & 8 != 0
        for x, y, x1, y1 in fills:
            protected[y:y1, x:x1] = True
            editable[y:y1, x:x1] = True
        out = gray(image)
        if source.shape != ref.shape or out.shape != ref.shape:
            raise ValueError("visual verification dimensions differ")
        lines, repairs, failures = [], [], []
        for text, box, poly, height in self.lines:
            x, y, x1, y1 = box
            sl = np.s_[y:y1, x:x1]
            record = dict(text=text, box=box)
            lines.append(record)
            if not 9 <= height <= 95 or protected[sl].mean() > .35:
                record['skipped'] = 'display or protected'
                continue
            sample = glyphs(ref[sl], poly, height)
            if sample is None:
                record['skipped'] = 'no isolated dark type'
                continue
            ink = sample[0]
            if (protected[sl] | ~valid[sl])[ink].any():
                record['skipped'] = 'protected ink'
                continue
            bad, metrics = lettering(ref[sl], out[sl], sample, height)
            record['metrics'] = metrics
            if not bad:
                continue
            # Never paste a rectangular crop. Restrict both attempts to the
            # original contours and paper within the lettering mask.
            radius = max(3, round(.11 * height))
            rim = grow(ink, radius) & (ref[sl] > 195)
            take = (grow(ink, 1) | rim) & editable[sl] & valid[sl] & ~protected[sl]
            if 'outline_gain' in bad:
                take |= grow(ink, max(5, round(.19 * height))) & editable[sl] & valid[sl] & ~protected[sl]
            for mode in ('mild', 'original'):
                candidate = out[sl].copy()
                raw = ref[sl][take]
                if mode == 'mild':
                    raw = np.clip((raw.astype(np.float32)-128)*1.10+128, 0, 255).astype(np.uint8)
                candidate[take] = raw
                if not lettering(ref[sl], candidate, sample, height)[0]:
                    image[sl][take] = raw[:, None]
                    out[sl][take] = raw
                    repairs.append(dict(box=box, text=text, checks=bad, mode=mode, before=metrics))
                    break
        for record, (_, box, poly, height) in zip(lines, self.lines):
            if 'metrics' not in record:
                continue
            x, y, x1, y1 = box
            sl = np.s_[y:y1, x:x1]
            sample = glyphs(ref[sl], poly, height)
            bad, record['metrics'] = lettering(ref[sl], out[sl], sample, height)
            if bad:
                failures.append(dict(box=box, checks=bad, text=record['text']))
        art, stats = artwork(source, out, ref, editable, valid, (flags & 4 != 0) & ~editable)
        return dict(lines=lines, repairs=repairs, failures=failures + art, **stats)


def compare_reads(report, reads):
    """OCR is noisy. A disagreement by itself calls for review, not a destructive edit."""
    warnings = []
    for line in report['lines']:
        if line.get('skipped', '').startswith(('display', 'protected')):
            continue
        if not read_matches(line['text'], line['box'], reads):
            warnings.append(dict(text=line['text'], box=line['box']))
    report['ocr_disagreements'] = warnings
