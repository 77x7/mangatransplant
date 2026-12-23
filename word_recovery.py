"""Reconstruct independently verified words without rewriting the rest of a scan."""
import re

import cv2
import numpy as np

import visual_qa as qa
from vector_type import check_fit, normalize


def soft_edges(ink, draw, guide, raster):
    """Allow an antialiased edge to move. Require one-to-one strokes and counters."""
    from vector_type import faithful
    # Keep the strong cores. Only discount grey edge pixels where the other
    # image also has coverage nearby. Never discard a whole component.
    reference = ink & ((guide < 90) | qa.grow(draw, 1) | ~qa.grow(raster > 48, 1))
    printed = draw & ((raster > 165) | qa.grow(ink, 1) | ~qa.grow(guide < 207, 1))
    if not faithful(reference, printed):
        return False
    for a, b in ((ink, draw), (draw, ink)):
        n, lab = cv2.connectedComponents(a.astype('uint8'))
        m, other = cv2.connectedComponents(b.astype('uint8'))
        if n != m or n < 2:
            return False
        pairs = np.unique(np.stack([lab[a & b], other[a & b]]), axis=1)
        if pairs.shape[1] != n-1 or len(set(pairs[0])) != n-1 or len(set(pairs[1])) != m-1:
            return False
        if qa.lost_counters(a, np.where(b, 0, 255).astype('uint8')):
            return False
    return True


def segments(text, sample, height):
    """Split only where an actual gap agrees with the OCR. Leave punctuation alone."""
    ink, labels, ids, areas = sample
    words = text.split()
    if not 1 <= len(words) <= 6 or not all(re.fullmatch("[A-Z]+[.,!?-]*", w) for w in words):
        return []
    parts = [w.rstrip(".,!?-") for w in words]
    rects = {j: cv2.boundingRect((labels == j).astype('uint8')) for j in ids}
    ordered = sorted(ids, key=lambda j: rects[j][0])
    # The largest whitespace gaps must agree with the number of words.
    if not ordered:
        return []
    right = np.maximum.accumulate([rects[j][0]+rects[j][2] for j in ordered])
    gaps = np.array([rects[j][0] for j in ordered[1:]]) - right[:-1]
    cuts = sorted((np.argsort(-gaps)[:len(words)-1]+1).tolist())
    if len(cuts) != len(words)-1 or any(gaps[i-1] < max(3, .11*height) for i in cuts):
        return []
    result = []
    for raw, word, group in zip(words, parts, np.split(ordered, cuts)):
        if not len(group):
            return []
        # Do not rely on a punctuation transcription to redraw punctuation.
        if raw != word:
            if len(group) <= len(word):
                return []
            core = group[:len(word)]
            last = max(rects[j][0]+rects[j][2] for j in core)
            if any(rects[j][0] < last-0.15*height for j in group[len(word):]):
                return []
            group = core
        mask = np.isin(labels, group)
        result.append((word, (mask, labels, group, areas)))
    return result


def match(engine, family, text, guide, out, sample, height, allowed, owned):
    token = normalize(text)
    if len(token) < 2:
        return None
    ink = sample[0]
    box = cv2.boundingRect(ink.view('uint8'))
    if box[3] < .55*height or box[3] > 1.35*height:
        return None
    target = np.where(qa.grow(ink, 2), 255-guide, 0).astype('uint8')
    choices = []
    engines = [engine] if family == engine.fonts.family else [
        e for e, _ in engine.search.faces if e.fonts.family == family]
    for e in engines:
        for face, chars in enumerate(e.fonts.chars):
            if not set(token) <= chars:
                continue
            result = e.fit(token, target, box, face, .05, ink, only_face=face)
            if not result:
                continue
            a, info = result
            if info['score'] < (.98 if len(text) == 2 else .97):
                continue
            reason, take, metrics = check_fit(
                a, info, guide, out, sample, height, allowed, owned, True, word_edges=True)
            if not reason:
                choices.append((a, info, take, metrics))
    choices.sort(key=lambda r: -r[1]['score'])
    if not choices or (len(choices) > 1 and choices[0][1]['score']-choices[1][1]['score'] < .008):
        return None
    return choices[0]


def recover(engine, ref, image, lines, records, allowed, owned):
    from dialogue_type import clear_margin, horizontal
    geometry = {(text, *box): (poly, height) for text, box, poly, height in lines}
    for row in records:
        if row['accepted'] or row.get('reason') not in ('stroke mismatch', 'component', 'similarity', 'no fit', 'stroke_weight'):
            continue
        text = row['text']
        if not text.isupper() or (' ' not in text and row.get('score', 0) < .93):
            continue
        # Part of a longer line waits for the whole line, or its other words stay a scan.
        if any(not r['accepted'] and text in r['text'].split() and len(r['text']) > len(text)
               and min(row['box'][2], r['box'][2]) - max(row['box'][0], r['box'][0])
               > .8*(row['box'][2]-row['box'][0])
               and abs(row['box'][1]+row['box'][3]-r['box'][1]-r['box'][3]) < .5*(r['box'][3]-r['box'][1])
               for r in records):
            continue
        poly, height = geometry[text, *row['box']]
        if not horizontal(poly):
            continue
        x, y, u, v = row['box']
        sl = np.s_[y:v, x:u]
        guide, out = ref[sl], image[sl]
        sample = qa.glyphs(guide, poly, height)
        if sample is None or owned[sl][sample[0]].any() or not allowed[sl][sample[0]].all():
            continue
        parts = segments(text, sample, height)
        if not parts:
            continue
        family = row.get('block_family') or row.get('family') or engine.fonts.family
        proposed = out.copy()
        take = np.zeros_like(guide, bool)
        runs = []
        for word, sub in parts:
            fit = match(engine, family, word, guide, out, sub, height, allowed[sl], owned[sl])
            if fit is None or not clear_margin(row.get('search', {}), fit[1]):
                runs.append(dict(text=word, source='scan'))
                continue
            a, info, zone, metrics = fit
            if (take & zone).any():
                runs.append(dict(text=word, source='scan'))
                continue
            proposed[zone] = 255-a[zone]
            take |= zone
            runs.append(dict(text=word, source='outline', face=info['face'], glyphs=info['glyphs'],
                             bounds=info['bounds'], score=info['score'], weight=metrics['weight']))
        fitted = [r for r in runs if r['source']=='outline']
        if not fitted:
            continue
        # Very soft or unrelated scan fragments beside a sharp word stand out.
        # Require a strong line match and comparable edge strength for mixed output.
        if len(fitted) < len(runs):
            if row.get('score', 0) < .94 or len({r['face'] for r in fitted}) != 1:
                continue
            if row.get('face') != fitted[0]['face']:
                continue
            if not compatible(proposed, parts):
                continue
        errors, metrics = qa.lettering(guide, proposed, sample, height)
        if errors or not .90 <= metrics['weight'] <= 1.10:
            continue
        out[take] = proposed[take]
        owned[sl] |= take
        search = row.get('search', {})
        search.update(decision='word-retry', previous_reason=row['reason'])
        faces = {r['face'] for r in fitted}
        box = row['box']
        row.clear()
        row.update(text=text, box=box, accepted=True, family=family, search=search, runs=runs,
                   face=fitted[0]['face'] if len(faces)==1 else 'mixed', metrics=metrics,
                   score=min(r['score'] for r in fitted), partial=len(fitted)<len(runs))


def compatible(image, parts):
    gradients = cv2.magnitude(*[cv2.Sobel(image, cv2.CV_32F, i, 1-i) for i in (0, 1)])
    edges = [np.percentile(gradients[qa.grow(sub[0], 1)], 80) for _, sub in parts]
    return min(edges) >= .8*max(edges)
