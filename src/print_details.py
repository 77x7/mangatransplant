"""Recover repeated vertical redraws and unobstructed art behind end plates."""

import re

import cv2
import numpy as np


def clean_footer(source, box, prints):
    """Require continuous through-strokes on an otherwise blank donor strip."""
    x, y, u, v = box
    h, w = v - y, u - x
    if min(h, w) < 20 or w < 2 * h or y < 0.8 * len(source) or v + 6 > len(source):
        return
    sl = np.s_[y - 5 : v + 5, x:u]
    s = source[sl]
    if (s[5:-5] < 70).mean() < 0.35:
        return
    choices = []
    for donor, safe, valid in prints:
        d = donor[sl].copy()
        ok = valid[sl]
        if ok.mean() < 0.9 or not safe[sl][ok].all():
            continue
        # Missing registration at a physical page edge is permissible only
        # on blank paper with a continuous, unprinted margin.
        if not ok.all():
            if x != 0 or not ok[:, w // 9 :].all():
                continue
            start = np.flatnonzero(ok.all(axis=0))[0]
            if d[:, start : start + 12].min() < 245 or not ok[:, start:].all():
                continue
            d[:, :start] = 255
        ink = d < 180
        if ink.mean() > 0.09 or np.max(ink.sum(1)) > 0.12 * w:
            continue
        n, _ids, st, _ = cv2.connectedComponentsWithStats(
            cv2.morphologyEx(
                ink.view("uint8"), cv2.MORPH_CLOSE, np.ones((3, 1), "uint8")
            )
        )
        # No isolated components, lettering or dot fragments in the donor.
        if n < 2 or any(
            b or height != len(d) for _, b, _, height, area in st[1:] if area > 2
        ):
            continue
        rim = np.zeros_like(ink)
        rim[:5] = rim[-5:] = True
        rim[:, -4:] = True
        if x:
            rim[:, :4] = True
        # Each crossing needs matching ink on both sides of the seam.
        kernel = np.ones((3, 5), "uint8")
        orig = s < 155
        if not orig[rim].any():
            continue
        if ((ink & rim) & (cv2.dilate(orig.view("uint8"), kernel) == 0)).any():
            continue
        if ((orig & rim) & (cv2.dilate(ink.view("uint8"), kernel) == 0)).any():
            continue
        choices.append((cv2.absdiff(d, s)[rim].mean(), d[5:-5]))
    if choices:
        return min(choices, key=lambda q: q[0])[1]


def vertical_redraws(source, guide, out, words, lines, effects):
    """Keep a stack of repeated italic sound labels, including the taper."""
    result = []
    words = sorted(words, key=lambda w: w["y"])
    for first in words:
        name = first["text"]
        if (
            not re.fullmatch("[A-Z]{2,5}", name)
            or not 0.17 < abs(first.get("r", 0)) < 0.8
        ):
            continue
        h = first["h"]
        cx = first["x"] + first["w"] / 2
        if h < 0.012 * len(source) or not 0.7 * h <= first["w"] <= 2.5 * h:
            continue
        group = [first]
        for w in words:
            if (
                w["text"] == name
                and 0.65 * h < w["y"] - group[-1]["y"] < 1.6 * h
                and abs(w["x"] + w["w"] / 2 - cx) < 0.42 * h
                and 0.7 * h < w["h"] < 1.35 * h
            ):
                group.append(w)
        if len(group) < 4 or sum(0.17 < abs(w.get("r", 0)) < 0.8 for w in group) < 3:
            continue
        if any(abs(cx - r["center"]) < h and first["y"] < r["box"][3] for r in result):
            continue
        lead = [
            w
            for w in words
            if re.fullmatch("[A-Z]{2,5}", w["text"])
            and 0.65 * h < first["y"] - w["y"] < 1.6 * h
            and abs(w["x"] + w["w"] / 2 - cx) < 0.5 * h
            and 0.17 < abs(w.get("r", 0)) < 0.8
        ]
        if len(lead) != 1:
            continue
        group = lead + group
        x = max(0, round(cx - 1.65 * h))
        u = min(source.shape[1], round(cx + 1.3 * h))
        y = max(0, round(group[0]["y"] - 0.6 * h))
        v = min(len(source), round(group[-1]["y"] + 3.25 * h))
        sl = np.s_[y:v, x:u]
        yy, xx = np.indices(source[sl].shape)
        xx += x
        yy += y
        keep = np.ones_like(xx, bool)
        # End near the narrowing stem, away from translated speech.
        keep &= (yy < group[-1]["y"] + 0.55 * h) | (abs(xx - cx) < 0.61 * h)
        for _, (l, t, r, b), _, _ in lines:
            if r <= x or l >= u or b <= y or t >= v:
                continue
            keep &= ~((xx >= l - 2) & (xx < r + 2) & (yy >= t - 2) & (yy < b + 2))
        # A translated balloon may end before the original word does.
        # Reserve the complete source row except for the repeated stem.
        for w in words:
            if w["x"] < x < w["x"] + w["w"] < cx and w["y"] > group[-1]["y"]:
                keep &= ~(
                    (yy >= w["y"] - 4)
                    & (yy < w["y"] + w["h"] + 4)
                    & (xx < w["x"] + w["w"] + 4)
                )
        if any(
            w not in group
            and w["x"] < u
            and w["x"] + w["w"] > x
            and y < w["y"] < v
            and not any(
                w["y"] < b
                and w["y"] + w["h"] > t
                and w["x"] < r
                and w["x"] + w["w"] > l
                for _, (l, t, r, b), _, _ in lines
            )
            for w in words
        ):
            continue
        if (cv2.absdiff(source[sl], guide[sl])[keep] > 110).mean() < 0.07:
            continue
        if (cv2.absdiff(source[sl], out[sl])[keep] > 110).mean() < 0.05:
            continue
        out[sl][keep] = source[sl][keep]
        effects.append(("reverse-drawing", cx, (y + v) / 2, u - x, v - y, sl, keep))
        for w in group:
            effects.append(
                (
                    w["text"].lower(),
                    w["x"] + w["w"] / 2,
                    w["y"] + w["h"] / 2,
                    w["w"],
                    w["h"],
                    sl,
                    keep,
                )
            )
        result.append(
            {"label": name, "center": cx, "box": [x, y, u, v], "count": len(group)}
        )
    return result


def hatch(guide, image, free):
    """Recover fine, coherent parallel lines that dot synthesis flattened."""

    def low(a, n):
        return cv2.blur(a, (n, n))

    def strength(a):
        gx, gy = [cv2.Sobel(a, cv2.CV_32F, i, 1 - i, scale=0.125) for i in (1, 0)]
        xx, xy, yy = low(gx * gx, 13), low(gx * gy, 13), low(gy * gy, 13)
        return np.hypot(xx - yy, 2 * xy) / (xx + yy + 1), xx + yy

    g = guide.astype("f")
    o = image.astype("f")
    if np.array_equal(g[free], o[free]):
        return np.zeros_like(free)
    coherence, power = strength(g)
    original = cv2.GaussianBlur(o, (5, 5), 0.95)
    prior, old_power = strength(original)
    # The same stroke must repeat across several independent scanlines.
    tone = low(g, 13)
    dark = (g < tone - 19).astype("uint8")
    repetitions = np.maximum(
        low(abs(np.diff(dark.astype("f"), axis=1, prepend=dark[:, :1])), 17),
        low(abs(np.diff(dark.astype("f"), axis=0, prepend=dark[:1, :])), 17),
    )
    evidence = (
        (coherence > 0.72)
        & (power > 120)
        & (tone > 123)
        & (tone < 231)
        & (repetitions > 0.18)
    )
    missing = (prior < 0.54) | (old_power < 0.35 * power)
    take = evidence & missing & free & (low(abs(original - g), 9) > 16)
    if take.sum() < 80:
        return np.zeros_like(free)
    # Keep a soft transition, and use only aligned English structure in
    # the gap. No hallucinated extensions through adjacent contours.
    mask = (low(take.astype("f"), 7) > 0.35).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    weight = cv2.GaussianBlur(mask.astype("f"), (11, 11), 2) * free
    # Keep the existing paper screen where its dots are well supported.
    high = o - original
    dots = (low(abs(high), 9) > 22) & (prior < 0.54)
    texture = high * low(dots.astype("f"), 7)
    restored = np.clip(
        g + 1.85 * (g - cv2.GaussianBlur(g, (7, 7), 1.25)) + texture, 0, 255
    )
    used = weight > 0.01
    image[used] = np.rint((o + (restored - o) * weight)[used])
    return used


def exposed_print(source, guide, image, allowed, lines, words, api, references):
    """Restrict reconstruction to removed source captions outside English text."""
    mask = np.zeros_like(allowed)
    for w in words:
        if len(w["text"]) < 3 or w["h"] > 85:
            continue
        x, y, u, v = [
            round(q) for q in (w["x"], w["y"], w["x"] + w["w"], w["y"] + w["h"])
        ]
        mask[max(0, y - 6) : v + 6, max(0, x - 6) : u + 6] = True
    for _, (x, y, u, v), _, _ in lines:
        mask[y:v, x:u] = False
    changed = cv2.blur(cv2.absdiff(source, image), (7, 7)) > 12
    mask &= allowed & changed
    fixed = np.zeros_like(mask)
    _n, ids, st, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(mask.view("uint8"), np.ones((15, 15), "uint8"))
    )
    count = donor_count = 0
    for j, (x, y, w, h, area) in enumerate(st[1:], 1):
        if area < 550 or w > 570 or h > 620:
            continue
        sl = np.s_[max(0, y - 145) : y + h + 145, max(0, x - 145) : x + w + 145]
        free = mask[sl] & (ids[sl] == j)
        if free.sum() < 220:
            continue
        g = guide[sl].astype("f")
        o = image[sl]
        if free.sum() >= 1600:
            prints = [(d[sl], safe[sl], valid[sl]) for d, safe, valid in references()]
            recovered = corroborated_screen(
                source[sl], g, o, free, prints, api.match_caption_print
            )
            donor_count += int(recovered.sum())
            fixed[sl] |= recovered
            free &= ~recovered
        used = hatch(g, o, free)
        fixed[sl] |= used
        count += int(used.sum())
        tone = cv2.GaussianBlur(g, (0, 0), 2)
        smooth = (
            cv2.morphologyEx(tone, cv2.MORPH_GRADIENT, np.ones((7, 7), "uint8")) < 23
        )
        gap = smooth & (tone > 130) & (tone < 235) & free & ~used
        if gap.sum() < 320:
            continue
        dots, covered = api.phase_screens(
            source[sl].astype("f"), g, gap, changed[sl], radius=145
        )
        o[covered] = dots[covered].round().clip(0, 255)
        fixed[sl] |= covered
    return fixed, {
        "hatching": count,
        "screen": int(fixed.sum()) - count - donor_count,
        "donor_screen": donor_count,
    }


def corroborated_screen(source, guide, image, free, prints, fit):
    """Replace a damaged screen only when two editions show the same artwork."""

    def avg(a, n=11):
        return cv2.blur(a, (n, n))

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), 1.3)

    s, g, o = (m.astype("f") for m in (source, guide, image))
    gs = blur(g)
    paper = (gs > 110) & (gs < 245)
    shared = (s == o) & (abs(blur(s) - gs) < 22) & paper
    best = np.zeros_like(g)
    if shared.sum() < 1700 or not free.any():
        return best > 0
    candidates = []
    for raw, safe, valid in prints:
        d = raw.astype("f")
        sample = shared & safe & valid & (abs(blur(d) - gs) < 24)
        if sample.sum() < 1500 or s[sample].std() < 26:
            continue
        matched = fit(d, s, sample)
        if not matched or matched[1] < 0.65:
            continue
        art, q = matched
        tone = blur(art)
        detail = avg(abs(art - tone))
        good = (avg(abs(tone - gs)) < 14) & (abs(tone - gs) < 29) & safe & valid
        good &= (detail > 18) & (avg(art) > 125) & (avg(art) < 243)
        candidates.append((art, tone, good, q, raw))
    if not candidates:
        return best > 0
    for art, tone, good, q, original in candidates:
        votes = np.zeros_like(free)
        for raw, safe, valid in prints:
            # A witness must come from a different edition, never the
            # adjusted version of the same source.
            if np.shares_memory(raw, original):
                continue
            witness = blur(raw.astype("f"))
            votes |= (
                safe
                & valid
                & (avg(abs(tone - witness)) < 13)
                & (abs(tone - witness) < 26)
            )
        take = free & votes & good & (avg(abs(art - o)) > 12)
        take &= avg(take.astype("f"), 7) > 0.68
        take &= q > best
        image[take] = np.rint(art[take]).clip(0, 255)
        best[take] = q
    return best > 0
