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


def stray_ink(ref, out, ink, height):
    """Find isolated dark fragments in the paper between English letters."""
    # An extra mark in a word space doesn't change either neighbouring glyph.
    # Require a complete output component, surrounded on both sides by type,
    # with most of its ink well clear of any reference edges.
    result = np.zeros_like(ink, dtype=bool)
    if not ink.any() or (ref > 220).mean() < .48:
        return result
    x, y, w, h = cv2.boundingRect(ink.astype(np.uint8))
    paper = cv2.erode(ref, np.ones((5, 5), np.uint8)) > 215
    new = (out < 110) & paper
    if new.sum() < 12:
        return result
    n, labels, stats, _ = cv2.connectedComponentsWithStats((out < 145).astype(np.uint8))
    a, b, width, component_height, area = stats.T
    count = np.bincount(labels[new], minlength=n)
    ok = (count >= 12) & (count >= .68 * area)
    ok &= (a > x) & (a + width < x + w) & (b >= y) & (b + component_height <= y + h)
    ok &= (component_height >= .25 * height) & (np.maximum(width, component_height) <= 1.25 * height)
    ok[0] = False
    return ok[labels]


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
    extra = int(stray_ink(ref, out, ink, height).sum())
    metrics = dict(glyph_components=len(ids), merged=merged, missing=missing, closed=closed,
                   stray_ink=extra,
                   weight=round(weight, 3), sharpness=round(sharpness, 3),
                   outline_loss=round(missing_white, 3), outline_gain=round(excess_white, 3))
    failures = [name for name, bad in (
        ('merged', merged), ('missing_ink', missing), ('closed_counter', closed),
        ('stray_ink', extra),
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


def edge_art(text, box, source, out, height):
    """Isolated Latin OCR hits on a cropped drawing or a large Japanese effect."""
    x, y, u, v = box
    h, w = source.shape
    # Keep ordinary words, standalone I/A, punctuation and interior type eligible.
    if min(x, y, w-u, h-v) > .15 * height or not re.fullmatch(
            r'[B-HJ-Z][ぁ-ヿ!?！]*', text.strip()):
        return False
    a, b = source[y:v, x:u], out[y:v, x:u]
    if (a < 80).mean() < .22:
        return False
    # A mixed-script display box can contain a real, separately checked subtitle.
    # Otherwise require evidence the surviving ink is the source drawing itself.
    stable = (cv2.absdiff(a, b) > 70).mean()
    if re.search('[ぁ-ヿ]', text) and height > .04*h:
        return stable < .12
    return stable < .05 or (stable < .2 and (a < 80).mean() > .7 and (b < 80).mean() > .7)


def paper_haze(source, out, ref, allowed):
    """Locate synthetic gray fill on line art where both originals show paper."""
    def fraction(m):
        return cv2.boxFilter(m.astype(np.float32), -1, (15, 15))

    # Require a coherent midtone patch without solid ink. Antialiased
    # contours and real printed dots normally contain deep blacks.
    mid = (out > 120) & (out < 246)
    density = fraction(mid)
    seed = (density > .86) & allowed
    if not seed.any():
        return seed
    seed &= (fraction(out < 100) < .015) & (fraction(source >= 246) > .48)
    seed &= (fraction((source > 105) & (source < 246)) < .25)
    seed &= fraction(ref >= 245) > .32
    _, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8))
    large = stats[:, cv2.CC_STAT_AREA] > 18
    large[0] = False
    if not large.any():
        return np.zeros_like(seed)
    # Follow the same fill out to its feather. Stop at intact art and type,
    # and never cross a protected boundary to reach another component.
    changed = cv2.absdiff(source, out) > 12
    body = mid & changed & (density > .24) & allowed
    joined = grow(body, 4) & allowed
    count, parts = cv2.connectedComponents(joined.astype(np.uint8))
    active = np.zeros(count, bool)
    active[parts[large[labels]]] = True
    active[0] = False
    take = active[parts] & grow(large[labels], 84) & allowed
    # Preserve existing dark strokes and their antialiasing.
    return take & ~grow(out < 70, 1) & ~((out >= 248) & (ref >= 245))


def lost_screen(src, out, boxes):
    """Find flattened areas of uniform printed dots well clear of lettering."""
    # Uniform at reading scale, strong ink and paper at the original scale.
    kernel = np.ones((11, 11), np.uint8)
    smooth = cv2.GaussianBlur(src, (0, 0), 1.6)
    detail = cv2.absdiff(src, smooth)
    tone = (cv2.blur(detail, (15, 15)) >= 64) & (cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, kernel) < 27)
    if not tone.any():
        return tone
    weakened = cv2.absdiff(out, cv2.GaussianBlur(out, (0, 0), 1.6))
    flat = (cv2.blur(weakened, (11, 11)) < 28) & (cv2.blur(out, (11, 11)) > 181)
    seed = tone & flat
    if seed.sum() < 80:
        return np.zeros_like(seed)
    clear = np.ones_like(seed)
    for x, y, u, v in boxes:
        pad = max(5, min(12, (v-y)//4))
        clear[max(0,y-pad):max(0,v+pad),max(0,x-pad):max(0,u+pad)] = False
    # Tilted or vertical sound labels may escape both OCR passes. Protect
    # newly solid ink over dots and its white surround, even without a box.
    solid = cv2.GaussianBlur(out, (0, 0), 1.0)
    new_ink = (solid < 96) & (out < 85)
    n, ids, marks, _ = cv2.connectedComponentsWithStats(new_ink.astype(np.uint8))
    # Tiny registration differences along a drawn contour can otherwise
    # protect fragments of a pale patch. Require a whole new stroke.
    paper = cv2.erode(smooth, np.ones((5, 5), np.uint8)) > 106
    introduced = np.bincount(ids[paper], minlength=n)
    area = marks[:, cv2.CC_STAT_AREA]
    glyph = (area >= 6) & (introduced >= .55 * area)
    glyph[0] = False
    clear &= ~grow(glyph[ids], 5)
    seed &= clear
    if seed.sum() < 80:
        return np.zeros_like(seed)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8))
    ok = stats[:, cv2.CC_STAT_AREA] >= 80
    ok[0] = False
    if not ok.any():
        return np.zeros_like(seed)
    # Continue through washed-out dots up to the original print boundary.
    # A pale fill may leave a few dark flecks, so follow the local loss
    # of contrast instead of testing individual pixels.
    faint = (cv2.blur(detail, (11, 11)).astype(np.int16) - cv2.blur(weakened, (11, 11)) > 17)
    faded = (cv2.blur(out, (9, 9)) > 155) & faint & clear
    regions = grow(faded, 11) & clear
    n, parts = cv2.connectedComponents(regions.astype(np.uint8))
    active = np.zeros(n, bool)
    active[parts[ok[lab]]] = True
    active[0] = False
    restore = grow(active[parts], 9) & grow(ok[lab], 112)
    return restore & clear & (src != out)


def restore_source_screen(source, image, report, source_lines):
    """Restore only unlettered artwork in same-language replacements before final OCR."""
    if report['failures'] or not source_lines or not report['lines']:
        return
    boxes = [line['box'] for line in report['lines']]
    for line in source_lines:
        x, y, w, h = (line[key] for key in ('x', 'y', 'w', 'h'))
        boxes.append((int(x), int(y), int(np.ceil(x+w)), int(np.ceil(y+h))))
    take = lost_screen(gray(source), gray(image), boxes)
    if take.any():
        image[take] = source[take]
        x, y, w, h = cv2.boundingRect(take.astype(np.uint8))
        report['repairs'].append(dict(box=[x, y, x+w, y+h], checks=['lost_screen'],
                                      mode='source dots', pixels=int(take.sum())))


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
        haze = paper_haze(source, out, ref, editable & valid & ~protected)
        if haze.any():
            # Use only the aligned donor. Reintroducing the source here can
            # restore the very letters the fill was supposed to remove.
            clean = cv2.addWeighted(ref, 1.65, cv2.GaussianBlur(ref, (5, 5), 1.2), -.65, 0)
            out[haze] = clean[haze]
            image[haze] = clean[haze, None]
            x, y, w, h = cv2.boundingRect(haze.astype(np.uint8))
            repairs.append(dict(box=[x, y, x+w, y+h], checks=['paper_haze'],
                                mode='aligned paper', pixels=int(haze.sum())))
        for text, box, poly, height in self.lines:
            x, y, x1, y1 = box
            sl = np.s_[y:y1, x:x1]
            record = dict(text=text, box=box)
            lines.append(record)
            if not 9 <= height <= 95 or protected[sl].mean() > .35:
                record['skipped'] = 'display or protected'
                continue
            if edge_art(text, box, source, out, height):
                record['skipped'] = 'edge artwork'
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
            if 'stray_ink' in bad:
                extra = stray_ink(ref[sl], out[sl], ink, height)
                if (extra & (~editable[sl] | ~valid[sl] | protected[sl])).any():
                    continue
                take |= grow(extra, 2) & (ref[sl] > 215) & editable[sl] & valid[sl] & ~protected[sl]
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
