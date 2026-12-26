"""Keep a tall white sound effect beside translated black-on-white lettering."""

import re

import cv2
import numpy as np


def stroke_tail(source, guide, take, height):
    """Trace white ink crossing the provisional cut before it meets the caption."""
    # A translated caption box can include a diagonal from the adjacent
    # drawing. Follow only connected source ink on the guide's dark exterior.
    # The first white rim from the left is a hard stop, even if the English
    # letter itself is black. Never traverse a rim into a letter or counter.
    support = source > 110
    seeds = take & (source > 200)
    edge = cv2.dilate(seeds.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    crossings = edge & ~take & support & (guide < 96)
    if not crossings.any():
        return np.zeros_like(take)
    # Constrain each crossing to a short continuation. A hand or white
    # balloon attached to the effect can otherwise flood the whole panel.
    kernel = np.ones((3, 3), "uint8")
    bright = (guide > 145) & ~take
    stop = np.maximum.accumulate(bright, axis=1)
    adjacent = support & ~take & ~stop & (guide < 145)
    reach = crossings & adjacent
    for _ in range(round(0.65 * height)):
        propagated = (cv2.dilate(reach.astype("uint8"), kernel) > 0) & adjacent
        if np.array_equal(propagated, reach):
            break
        reach = propagated
    fringe = (cv2.dilate(reach.astype("uint8"), kernel) > 0) & (source > 12)
    return (reach | fringe) & ~take & ~stop


def edge_probe(source, guide, inside):
    """Sample beyond the restored mask independently of the tracing algorithm."""
    core = (inside & (source > 195)).astype("uint8")
    border = cv2.dilate(core, np.ones((3, 3), "uint8")) > 0
    return border & ~inside & (source > 190) & (guide < 70)


def clipped_pixels(probes, output):
    if output.ndim == 3:
        output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
    return sum(int((output[sl][probe] < 90).sum()) for sl, probe in probes)


def restore(
    source,
    guide,
    out,
    lines,
    source_words,
    dialogue,
    effects,
    suppressed,
    likely_dialogue,
):
    restored = []
    for text, (x, y, u, v), poly, height in lines:
        if (
            not re.fullmatch("[A-Z]{3,10}", text)
            or likely_dialogue(text)
            or not 12 <= height <= 42
            or u - x < 2 * height
        ):
            continue
        mask = np.zeros((v - y, u - x), np.uint8)
        cv2.fillConvexPoly(mask, poly, 1)
        inside = mask.astype(bool)
        raw = guide[y:v, x:u][inside]
        if not len(raw) or (raw < 70).mean() < 0.5 or (raw > 165).mean() < 0.08:
            continue
        # A separate translated caption sets the limit of the effect. Its
        # black strokes and white edging must not be brought back.
        h = round(height)
        nearby = [
            w
            for w in source_words
            if x - h < w["x"] < u + h
            and v <= w["y"] < v + 2 * h
            and w["w"] >= 2 * h
            and w["h"] >= h
        ]
        if len(nearby) != 1:
            continue
        word = nearby[0]
        cut = int(word["x"]) - 1
        top, left = max(0, y - h), max(0, cut - 5 * h)
        bottom = min(len(source), round(word["y"] + word["h"] + 4 * h))
        if cut <= left or (source[y:v, x:u][inside] < 70).mean() < 0.77:
            continue
        strip = source[top:bottom, left:cut]
        # Require a damaged, multi-stroke white drawing on a dark field.
        # Narrow background speed lines alone cannot supply this evidence.
        white = strip > 160
        thick = cv2.distanceTransform(white.astype("uint8"), cv2.DIST_L2, 5) >= 2.1
        rows = np.sum(
            np.diff(np.pad(thick.astype(int), ((0, 0), (1, 1))), axis=1) == 1, axis=1
        )
        if (strip < 60).mean() < 0.57 or (rows >= 3).sum() < h:
            continue
        sl = np.s_[top:bottom, left:u]
        yy, xx = np.indices(out[sl].shape)
        take = ((xx + left < cut + round(0.16 * h)) | (yy + top < v)) & ~dialogue[sl]
        # Never restore through an unrelated caption.
        if any(
            a < cut
            and c > left
            and b < bottom
            and d > top
            and (a, b, c, d) != (x, y, u, v)
            and not (b >= v - h and c > cut + h)
            for _, (a, b, c, d), _, _ in lines
        ):
            continue
        damage = (
            (strip > 175) & (out[top:bottom, left:cut] < 85) & take[:, : cut - left]
        )
        if damage.sum() < 0.5 * h * h:
            continue
        tail = stroke_tail(source[sl], guide[sl], take, h)
        take |= tail
        out[sl][take] = source[sl][take]
        effects.append(
            (
                "reverse-drawing",
                (left + u) / 2,
                (top + bottom) / 2,
                u - left,
                bottom - top,
                sl,
                take,
            )
        )
        suppressed.append(((x + u) / 2, (y + v) / 2, u - x, v - y, text))
        restored.append(
            {
                "label": text,
                "box": [left, top, u, bottom],
                "pixels": int(damage.sum()),
                "extended_pixels": int(tail.sum()),
            }
        )
    return restored
