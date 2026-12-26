"""Recover scanned dialogue from its aligned ink and keyline, without trusting OCR spelling."""
import re

import cv2
import numpy as np

import visual_qa as qa
from dialogue_type import horizontal
from vector_type import edge_curve


def isolate(guide, poly, height, count):
    # A neighbouring black panel can spoil the global paper test. Select only
    # bounded letter-sized islands that lie almost entirely inside the line.
    inside = np.zeros_like(guide)
    cv2.fillConvexPoly(inside, poly, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 128).astype('uint8'))
    x, y, w, h, area = stats.T
    hit = np.bincount(labels[inside > 0], minlength=n)
    ok = (hit >= .72*area) & (x > 0) & (y > 0)
    ok &= (x+w < guide.shape[1]) & (y+h < len(guide))
    ok &= (h >= .46*height) & (h <= 1.4*height) & (w <= 2.4*height)
    ok &= (area >= .043*height**2) & (area < .97*height**2)
    ok[0] = False
    ids = np.flatnonzero(ok)
    if not max(2, .65*count) <= len(ids) <= count+1:
        return None
    ink = ok[labels]
    rim = qa.grow(ink, 2) & ~ink
    if (guide[rim] > 163).mean() < .72:
        return None
    return ink, labels, ids, area


def recover(ref, image, lines, records, allowed, owned):
    fitted = {(r['text'], *r['box']) for r in records if r['accepted']}
    curve = edge_curve(2.55)
    result = []
    for text, box, poly, height in sorted(lines, key=lambda l: -len(l[0])):
        if (text, *box) in fitted or not 15 <= height <= 55 or not horizontal(poly):
            continue
        if not re.fullmatch(r"[A-Z0-9 .,!?…'’\-]+", text):
            continue
        count = sum(c.isalnum() for c in text)
        if count < 3:
            continue
        x, y, u, v = box
        sl = np.s_[y:v, x:u]
        guide, out = ref[sl], image[sl]
        sample = isolate(guide, poly, height, count)
        if not sample:
            continue
        ink, labels, ids, area = sample
        if not allowed[sl][ink].all() or owned[sl][ink].any():
            continue
        zone = qa.grow(ink, 1) & (ink | (labels == 0))
        if (~allowed[sl][zone]).any() or owned[sl][zone].any():
            continue
        # Recover only paper corroborated by the guide. Keep neighbouring
        # outlines, punctuation and graphics outside the original keyline.
        rim = qa.grow(ink, max(2, round(.16*height))) & (guide > 176)
        rim &= allowed[sl] & ~owned[sl] & ~zone
        candidate = out.copy()
        candidate[zone] = curve[guide[zone]]
        candidate[rim] = np.maximum(candidate[rim], curve[guide[rim]])
        errors, metrics = qa.lettering(guide, candidate, sample, height)
        before = qa.lettering(guide, out, sample, height)[1]
        if errors or not .90 <= metrics['weight'] <= 1.1:
            continue
        if metrics['sharpness'] < before['sharpness'] and before['outline_loss'] <= metrics['outline_loss']:
            continue
        out[:] = candidate
        owned[sl] |= zone
        result.append(dict(text=text, box=box, metrics=metrics, before=before))
    return result
