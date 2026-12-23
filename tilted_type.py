"""Fit small, slanted Scoundrel asides directly against the aligned English pixels."""
from dataclasses import dataclass, replace
import re

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw

import visual_qa as qa


@dataclass
class Line:
    text: str
    box: tuple
    center: tuple
    width: float
    height: float
    angle: float


def candidates(lines):
    found = []
    for text, box, poly, height in lines:
        # The face has capitals only. OCR reads some of them as lowercase.
        if re.fullmatch(r"[a-z .?!'-]+", text):
            text = text.upper()
        # Nobody prints two dots.
        text = re.sub(r"(?<!\.)\.\.(?!\.)", "...", text)
        if (poly is None or not 13 <= height <= 50 or not 3 <= len(text) <= 32
                or not re.fullmatch(r"[A-Z ,.?!'-]+", text)
                or sum(c.isalpha() for c in text) < 2):
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(np.asarray(poly, np.float32))
        if w < h:
            w, h, angle = h, w, angle - 90
        angle = (angle + 90) % 180 - 90
        if not 3 <= abs(angle) <= 28 or not 1.1*h <= w <= min(420, .59*h*len(text)):
            continue
        found.append(Line(text, tuple(box), (cx+box[0], cy+box[1]), w, h, angle))
    return found


def adjacent(a, b):
    if abs(a.angle-b.angle) > 7 or not .70 <= a.height/b.height <= 1.43:
        return False
    dx, dy = np.subtract(b.center, a.center)
    theta = np.radians((a.angle+b.angle)/2)
    along = dx*np.cos(theta) + dy*np.sin(theta)
    across = dy*np.cos(theta) - dx*np.sin(theta)
    pitch = (a.height+b.height)/2
    return .63*pitch < abs(across) < 1.5*pitch and abs(along) < max(pitch, .25*max(a.width,b.width))


def shape(font, text, gap=0):
    """Bitmap of a line. gap widens the space round apostrophes, which letterers do by hand."""
    parts = re.split("(')", text) if gap else [text]
    places, x = [], 0.
    for part in filter(None, parts):
        places.append((part, x))
        x += font.getlength(part) + gap
    top, bottom = font.getbbox(text)[1::2]
    canvas = Image.new("L", (int(x)+80, int(bottom-top)+80))
    for part, left in places:
        layer = Image.new("L", canvas.size)
        ImageDraw.Draw(layer).text((40+left, 40-top), part, font=font, fill=255)
        canvas = ImageChops.lighter(canvas, layer)
    return np.asarray(canvas)


def fit(font, line, guide, gap=0):
    """Fit one shaped outline, estimating print weight separately from scan blur."""
    from scipy.optimize import least_squares

    bitmap = shape(font, line.text, gap)
    x, y, w, h = cv2.boundingRect(bitmap)
    if not w or not h or not .56 < line.width*h/(line.height*w) < 1.48:
        return None
    binary = np.pad((bitmap[y:y+h, x:x+w] >= 128).astype('uint8'), 10)
    field = (cv2.distanceTransform(binary, cv2.DIST_L2, 5)
             - cv2.distanceTransform(1-binary, cv2.DIST_L2, 5))
    cx, cy = np.subtract(line.center, line.box[:2])
    rot = cv2.getRotationMatrix2D((0, 0), -line.angle, 1)
    rot[:, 2] = cx, cy
    size = guide.shape[::-1]

    def stamp(params, scale=3):
        dx, dy, width, height, slope, trim, _ = params
        sx, sy = width/w, height/h
        local = np.array([[sx, 0, dx-width/2-10*sx],
                          [slope/w, sy, dy-height/2-10*sy-slope*(.5+10/w)], [0, 0, 1]])
        matrix = (rot @ local) * scale
        matrix[:, 2] += (scale-1)/2
        z = cv2.warpAffine(field, matrix, (size[0]*scale, size[1]*scale), borderValue=-10)
        return cv2.resize(np.clip((z*sy-trim)*scale+.5, 0, 1), size, interpolation=cv2.INTER_AREA)

    start = np.array([0., 0., line.width-5, line.height*.84, 0., .12, 1.])
    target = (255-guide).astype('f')/255
    region = qa.grow(stamp(start) > .1, 4)

    def error(params):
        blurred = cv2.GaussianBlur(stamp(params), (9, 9), params[-1])
        return (blurred-target)[region]

    def jac(params):
        base = error(params)
        steps = np.array([.08, .08, .12, .12, .12, .05, .04])
        return np.stack([(error(params+v)-base)/d for v, d in zip(np.diag(steps), steps)], 1)

    bounds = np.array([5, 5, 8, min(6, line.height*.32), 5, .52, .52])
    result = least_squares(error, start, jac=jac, bounds=(start-bounds, start+bounds),
                           loss='soft_l1', f_scale=.16, max_nfev=24)
    p = result.x
    alpha = stamp(p, 8)
    zone = qa.grow(alpha > .1, 2)
    predicted = cv2.GaussianBlur(alpha, (9, 9), p[-1])
    norm = np.linalg.norm(predicted[zone])*np.linalg.norm(target[zone])
    score = float(np.sum(predicted[zone]*target[zone])/max(1e-6, norm))
    info = dict(score=round(score, 5), angle=round(line.angle, 3),
                trim=round(float(p[-2]), 3), blur_px=round(float(p[-1]), 3))
    return alpha, info


def solid(mask, area):
    """Differences larger than the jitter of a scanned letter's edge.

    A dot or a stroke leaves a compact patch. A slightly thicker edge leaves single pixels.
    """
    count = int(mask.sum())
    if not count:
        return False
    stats = cv2.connectedComponentsWithStats(mask.astype('uint8'))[2]
    return count > max(2, .01*area) or stats[1:, 4].max() > 10


def refit(font, face, line, guide):
    """Fit again from other starts, for a line whose box also holds a stroke of the drawing.

    Returns the best fit and its text. A comma may be printed which OCR left out.
    """
    theta = np.radians(line.angle)
    texts = [line.text] + ([line.text+","] if line.text[-1].isalpha() and "," in face.chars[0] else [])
    best = None
    for text in texts:
        for side in (1, -1):
            for cut in (.25, .5):
                step = cut*line.height
                if step > .25*line.width:
                    continue
                start = replace(line, text=text, width=line.width-step, center=(
                    line.center[0]+side*step/2*np.cos(theta), line.center[1]+side*step/2*np.sin(theta)))
                result = fit(font, start, guide)
                if result and (best is None or result[1]['score'] > best[0][1]['score']+.003):
                    best = result, text
    return best


def check(alpha, guide, old, allowed, owned, height):
    draw = alpha > .5
    zone = qa.grow(alpha > .08, 2)
    if not draw.any() or not allowed[zone].all() or (owned & qa.grow(draw, 1)).any():
        return 'protected', None
    # No detached punctuation, invented strokes or replacement of nearby artwork.
    ink = (guide < 128) & zone
    area = ink.sum()
    if (solid(draw & ~qa.grow(guide < 180, 1), area) or solid(ink & ~qa.grow(draw, 1), area)):
        return 'stroke', None
    # The scanned letters may have been thickened before. Their soft edge shows in the guide.
    if solid((old < 128) & (guide > 200) & zone & ~qa.grow(draw, 1), area):
        return 'neighbor', None
    # A thin white rim lets letters touch dark art here and there.
    if solid((guide < 128) & qa.grow(ink, 1) & ~zone, 3*area):
        return 'border', None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype('uint8'))
    sample = ink, labels, np.arange(1, n), stats[:, 4]
    out = old.copy()
    out[zone] = np.rint(255*(1-alpha[zone]))
    errors, metrics = qa.lettering(guide, out, sample, height)
    if errors or not .90 <= metrics['weight'] <= 1.10:
        return ','.join(errors) or 'weight', None
    return None, (zone, out, metrics)


def refine_spacing(line, alpha, guide, info):
    """Refine isolated outlines by one pixel each, without resampling or joining them."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > .5).astype('uint8'))
    if count - 1 != len(line.text.replace(" ", "")):
        return None
    zone = qa.grow(alpha > .08, 2)
    missing = zone & (guide < 128) & ~qa.grow(alpha > .5, 1)
    if not missing.any():
        return None
    target = (255-guide).astype('f')/255

    def score(layer, area):
        pred = cv2.GaussianBlur(layer, (9, 9), info['blur_px'])[area]
        ref = target[area]
        return float(pred @ ref / max(1e-6, np.linalg.norm(pred)*np.linalg.norm(ref)))

    result = alpha.copy()
    shifts = []
    for j in range(1, count):
        if stats[j, 3] < .5*line.height:
            continue
        fragment = qa.grow(labels == j, 1) & (alpha > 0)
        if ((labels != 0) & (labels != j) & fragment).any():
            continue
        glyph = np.where(fragment, alpha, 0)
        other = result - glyph
        if (other < 0).any():
            continue
        local = qa.grow(fragment, 2)
        baseline = score(result, local)
        best = baseline
        choice = None
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted = np.roll(glyph, (dy, dx), axis=(0, 1))
            if shifted[[0, -1]].any() or shifted[:, [0, -1]].any():
                continue
            if (qa.grow(shifted > .5, 1) & (other > .5)).any():
                continue
            candidate = np.maximum(other, shifted)
            value = score(candidate, local)
            if value > best and value > baseline + .003:
                best = value
                choice = candidate, dx, dy
        if choice is not None:
            result, dx, dy = choice
            shifts.append((j, dx, dy))
    area = zone | qa.grow(result > .08, 2)
    value = score(result, area)
    if (missing & ~qa.grow(result > .5, 1)).any():
        return None
    if value >= max(.975, info['score']+.003, score(alpha, area)+.003):
        return value, result, shifts
    return None


def apply(engine, ref, image, lines, records, allowed, owned):
    """Require independent evidence on adjacent lines. Never use an SFX as an anchor."""
    faces = [e.fonts for e, _ in engine.search.faces
             if (e.fonts.family or '').replace(' ', '').lower() in
             ('ccscoundrel-bold', 'ccscoundrelbold', 'ccscoundrelw05bold')]
    if not faces:
        return
    face = faces[0]
    options = candidates(lines)
    if len(options) < 2:
        return
    font = face.faces[0].font_variant(size=176)
    matches = []
    for line in options:
        if not any(adjacent(line, b) for b in options) or not set(line.text) <= face.chars[0]:
            continue
        x, y, u, v = line.box
        sl = np.s_[y:v, x:u]
        result = fit(font, line, ref[sl])
        if result is None:
            continue
        alpha, info = result
        glyphs = line.text
        if info['score'] < .955 and len(line.text) >= 6:
            again = refit(font, face, line, ref[sl])
            if again and again[0][1]['score'] >= .965:
                (alpha, info), glyphs = again
        row = dict(text=line.text, box=list(line.box), family=face.family, face='Bold',
                   glyphs=glyphs, accepted=False, search=dict(decision='tilted'), **info)
        records.append(row)
        if info['score'] < .955:
            row['reason'] = 'similarity'
            continue
        reason, checked = check(alpha, ref[sl], image[sl], allowed[sl], owned[sl], line.height)
        if reason == 'stroke':
            retry = refine_spacing(line, alpha, ref[sl], info)
            if retry:
                score, adjusted, shift = retry
                reason, checked = check(adjusted, ref[sl], image[sl], allowed[sl], owned[sl], line.height)
                if not reason:
                    row.update(score=round(score, 5), spacing_shift=shift)
        if reason == 'merged' and "'" in line.text:
            for gap in (1, 2, 3):
                retry = fit(font, line, ref[sl], gap)
                if retry is None or retry[1]['score'] < info['score']-.01:
                    continue
                reason, checked = check(retry[0], ref[sl], image[sl], allowed[sl], owned[sl], line.height)
                if not reason:
                    row.update(retry[1], apostrophe_gap=gap)
                    break
        if reason:
            row['reason'] = reason
            continue
        row['reason'] = 'no companion'
        matches.append((line, row, sl, checked))
    for line, row, sl, (zone, out, metrics) in sorted(matches, key=lambda m: -m[1]['score']):
        if not any(adjacent(line, b) for b, *_ in matches):
            continue
        # Close lines share their paper and soft edges, never their strokes.
        overlap = zone & owned[sl]
        if (overlap & (image[sl] < 128) & (out < 128)).any():
            row['reason'] = 'overlapping fit'
            continue
        out[overlap] = np.minimum(out, image[sl])[overlap]
        image[sl][zone] = out[zone]
        owned[sl][zone] = True
        row.pop('reason')
        row.update(accepted=True, metrics=metrics)
