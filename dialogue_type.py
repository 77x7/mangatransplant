"""Use independently verified neighbours to retry difficult dialogue, never to infer words."""
from collections import Counter
import re

import cv2
import numpy as np

import visual_qa as qa
from vector_type import check_fit, normalize


def center(box):
    x, y, u, v = box
    return (x+u)/2, (y+v)/2


def horizontal(poly):
    if poly is None:
        return False
    (_, _), (w, h), angle = cv2.minAreaRect(np.asarray(poly, np.float32))
    return abs((angle + (90 if h > w else 0) + 90) % 180 - 90) <= 9


def neighbours(box, height, anchors, guide, *, reach=3.7):
    """Separate columns, small asides and rotated lettering from the main stack."""
    x, y, u, v = box
    cx, cy = center(box)
    result = []
    for row, size in anchors:
        a, b, c, d = row["box"]
        mx, my = center(row["box"])
        if not (.80 <= size/height <= 1.25 and .72*height < abs(my-cy) < reach*height):
            continue
        if abs(mx-cx) > .85*height or min(u, c)-max(x, a) < .55*min(u-x, c-a):
            continue
        # A rule between neighbouring lines is evidence for separate boxes.
        top, bottom = sorted((int(my), int(cy)))
        left, right = max(a, x), min(c, u)
        if (guide[top:bottom, left:right] < 90).mean(axis=1).max() > .86:
            continue
        result.append(row)
    return result


def consensus(rows):
    votes = Counter(r["family"] for r in rows)
    if not votes:
        return None
    family, count = votes.most_common(1)[0]
    return family if count >= 2 and count*3 >= len(rows)*2 else None


def family_fit(engine, family, text, guide, out, sample, height, allowed, owned):
    """Compare styles independently. Alternate key sets compete within one face."""
    token = normalize(text)
    if not token:
        return None
    ink = sample[0]
    target = np.where(qa.grow(ink, 2), 255-guide, 0).astype("uint8")
    box = cv2.boundingRect(ink.view("uint8"))
    fits = []
    engines = [engine] if engine.fonts.family == family else []
    engines.extend(e for e, _ in engine.search.faces if e.fonts.family == family)
    for e in engines:
        for face, chars in enumerate(e.fonts.chars):
            if not set(token) <= chars:
                continue
            best = None
            forms = (False, True) if e.try_forms or e.preferences[face] else (None,)
            for alternate in forms:
                word = token if alternate is not None else token.upper()
                result = e.fit(word, target, box, face, .05, ink, only_face=face,
                               alternate=alternate)
                if not result or result[1]["score"] < .967:
                    continue
                reason, take, metrics = check_fit(
                    *result, guide, out, sample, height, allowed, owned, True)
                if reason is None and (best is None or result[1]["score"] > best[1]["score"]):
                    best = (*result, take, metrics)
            if best:
                fits.append(best)
    fits.sort(key=lambda fit: -fit[1]["score"])
    if not fits or fits[0][1]["score"] < .975:
        return None
    if len(fits) > 1 and fits[0][1]["score"]-fits[1][1]["score"] < .008:
        return None
    return fits[0]


def clear_margin(search, info):
    competition = [c["score"] for c in search.get("candidates", [])
                   if c["family"] != info["family"] and c["intact"] and not c.get("rejected")]
    return not competition or info["score"] - max(competition) >= .008


def recover_emphasis(engine, text, guide, out, sample, height, allowed, owned, prior, metrics, search):
    result = family_fit(engine, prior["family"], text, guide, out, sample, height, allowed, owned)
    if result is None:
        return None
    _, info, _, check = result
    if (info["score"] > prior["score"] and clear_margin(search, info)
            and abs(1-check["weight"]) + .025 < 1-metrics["weight"]):
        return result
    return None


def word_runs(engine, family, text, guide, out, sample, height, allowed, owned):
    """Only split at visible word gaps. Require every word and the complete line to pass."""
    words = text.split()
    if not 2 <= len(words) <= 5 or any(not re.fullmatch("[A-Z]{2,}", w) for w in words):
        return None
    ink, labels, ids, areas = sample
    if len(ids) != sum(map(len, words)):
        return None
    ids = sorted(ids, key=lambda j: np.nonzero(labels == j)[1].min())
    start = 0
    right = None
    draw = np.zeros_like(guide)
    runs = []
    for word in words:
        group = np.asarray(ids[start:start+len(word)])
        start += len(word)
        mask = np.isin(labels, group)
        x, y, w, h = cv2.boundingRect(mask.view("uint8"))
        if right is not None and x-right < max(3, .10*height):
            return None
        right = x+w
        result = family_fit(engine, family, word, guide, out, (mask, labels, group, areas),
                            height, allowed, owned)
        if not result:
            return None
        raster, info, take, metrics = result
        if (draw[take] > 0).any():
            return None
        draw[take] = raster[take]
        runs.append(dict(text=word, face=info["face"], glyphs=info["glyphs"],
                         score=info["score"], bounds=info["bounds"]))
    if len({r["face"] for r in runs}) == 1:
        return None
    info = dict(family=family, face="mixed", runs=runs, score=min(r["score"] for r in runs),
                glyphs=" ".join(r["glyphs"] for r in runs))
    reason, take, metrics = check_fit(draw, info, guide, out, sample, height, allowed, owned, True)
    return None if reason else (draw, info, take, metrics)


def recover_blocks(engine, ref, image, lines, records, allowed, owned):
    # Freeze the votes before retrying. A recovered line cannot justify another.
    by_key = {(t, *box): (p, h) for t, box, p, h in lines}
    anchors = []
    for row in records:
        poly, h = by_key[row["text"], *row["box"]]
        if (row["accepted"] and row["score"] >= .975 and row["text"].isupper()
                and horizontal(poly)):
            anchors.append((row, h))
    for row in records:
        text, box = row["text"], row["box"]
        if not text.isupper():
            continue
        poly, height = by_key[text, *box]
        if not horizontal(poly):
            continue
        near = neighbours(box, height, anchors, ref)
        family = consensus(near)
        if family:
            row["block_family"] = family
            row["block_votes"] = sum(r["family"] == family for r in near)
        if row["accepted"] or row.get("reason") in ("neighbor", "protected"):
            continue
        if not family and " " not in text:
            continue
        x, y, u, v = box
        sl = np.s_[y:v, x:u]
        sample = qa.glyphs(ref[sl], poly, height)
        if sample is None or owned[sl][sample[0]].any() or not allowed[sl][sample[0]].all():
            continue
        args = (engine, family or engine.fonts.family, text, ref[sl], image[sl],
                sample, height, allowed[sl], owned[sl])
        result = family_fit(*args) if family else None
        if result is None:
            result = word_runs(*args)
        if result is None:
            continue
        # A block cannot overrule the normal inventory's ambiguity veto.
        if not clear_margin(row.get("search", {}), result[1]):
            continue
        accept(row, result, image[sl], owned[sl])
    recover_columns(engine, ref, image, lines, records, allowed, owned, anchors)


def accept(row, result, out, owned):
    raster, info, take, metrics = result
    out[take] = 255-raster[take]
    owned[take] = True
    if "runs" in info:
        # A rejected whole-line fit may have left bounds and shaping metadata.
        for key in set(row) - {"text", "box", "search", "block_family", "block_votes"}:
            del row[key]
    row.pop("reason", None)
    row.update(info)
    row.update(accepted=True, metrics=metrics)
    row.setdefault("search", {})["decision"] = "words" if info.get("runs") else "block"


def restore_overlaps(ref, image, lines, records, allowed, owned):
    """Restore missing scan ink before signing a neighbouring crop that overlaps it."""
    signed = [r["box"] for r in records if r["accepted"]]
    geometry = {(t, *box): (p, h) for t, box, p, h in lines}
    for row in records:
        if row["accepted"] or row.get("reason") in ("protected", "neighbor"):
            continue
        x, y, u, v = row["box"]
        overlaps = [(a, b, c, d) for a, b, c, d in signed
                    if max(a, x) < min(c, u) and max(b, y) < min(d, v)]
        if not overlaps:
            continue
        poly, height = geometry[row["text"], x, y, u, v]
        sl = np.s_[y:v, x:u]
        g, out = ref[sl], image[sl]
        sample = qa.glyphs(g, poly, height)
        if not sample or not allowed[sl][sample[0]].all() or owned[sl][sample[0]].any():
            continue
        if qa.lettering(g, out, sample, height)[0] != ["missing_ink"]:
            continue
        ink, labels, ids, areas = sample
        lost = np.bincount(labels[ink & (g < 100) & (out > 180)], minlength=len(areas))
        missing = np.isin(labels, ids[lost[ids] > .48 * areas[ids]])
        if not any(missing[max(b-y, 0):d-y, max(a-x, 0):c-x].any() for a,b,c,d in overlaps):
            continue
        take = qa.grow(missing, 1) & (g < out) & ((labels == 0) | missing)
        if owned[sl][take].any() or not allowed[sl][take].all():
            continue
        candidate = out.copy()
        candidate[take] = g[take]
        if not qa.lettering(g, candidate, sample, height)[0]:
            out[take] = candidate[take]
            owned[sl][take] = True
            row["restored_scan_pixels"] = int(take.sum())


def recover_columns(engine, ref, image, lines, records, allowed, owned, anchors):
    """Separate a narrow vertical balloon from an adjacent centred text column."""
    from print_recovery import _upright_paper

    if len(anchors) < 3:
        return
    regions = [(x, y, x+p.shape[1], y+len(p)) for x, y, p in _upright_paper(ref)]
    for left, top, right, bottom in regions:
        for sign in (1, -1):
            side = right if sign == 1 else left
            nearby = [(r, h) for r, h in anchors if
                      0 < sign*(center(r["box"])[0]-side) < 5*h
                      and top-4*h < center(r["box"])[1] < bottom+4*h]
            if len(nearby) < 3:
                continue
            height = float(np.median([h for _, h in nearby]))
            cx = float(np.median([center(r["box"])[0] for r, _ in nearby]))
            column = [r for r, h in nearby if abs(center(r["box"])[0]-cx) < .55*height
                      and .8 < h/height < 1.25]
            family = consensus(column)
            if not family or len(column) < 3:
                continue
            ys = sorted(center(r["box"])[1] for r in column)
            gaps = [d for d in np.diff(ys) if .88*height < d < 1.55*height]
            if len(gaps) < 2:
                continue
            pitch = float(np.median(gaps))
            for lo, hi in zip(ys, ys[1:]):
                n = round((hi-lo)/pitch)
                if not 2 <= n <= 5 or abs((hi-lo)/n-pitch) > .1*pitch:
                    continue
                for j in range(1, n):
                    cy = lo+(hi-lo)*j/n
                    if not top <= cy <= bottom:
                        continue
                    recover_row(engine, ref, image, lines, records, allowed, owned,
                                family, (left, top, right, bottom), sign, cx, cy, height)


def split_token(raw, count, sign):
    """Keep a contiguous word, never collapse gaps between OCR words."""
    if count < 4 or not re.fullmatch("[A-Z']+(?: [A-Z']+)?", raw):
        return None
    token = raw[-count:] if sign == 1 else raw[:count]
    extra = raw[:-count] if sign == 1 else raw[count:]
    if re.fullmatch("[A-Z]{1,3}", extra.strip()) and re.fullmatch("[A-Z]+(?:'[A-Z]+)?", token):
        return token
    return None


def recover_row(engine, ref, image, lines, records, allowed, owned,
                family, region, sign, cx, cy, height):
    left, top, right, bottom = region
    half = abs(cx-(right if sign == 1 else left))-4
    x, u = round(cx-half), round(cx+half)
    y, v = round(cy-.85*height), round(cy+.85*height)
    if x < 0 or y < 0 or u > ref.shape[1] or v > len(ref) or half < height:
        return
    sl = np.s_[y:v, x:u]
    p = np.int32([[2, .35*height], [u-x-2, .35*height],
                  [u-x-2, 1.35*height], [2, 1.35*height]])
    sample = qa.glyphs(ref[sl], p, height)
    if not sample or owned[sl][sample[0]].any() or not allowed[sl][sample[0]].all():
        return
    a, b, w, h = cv2.boundingRect(sample[0].view("uint8"))
    if abs(x+a+w/2-cx) > .3*height or not .7*height < h < 1.16*height:
        return
    matches = {}
    for raw, (l, t, r, d), _, _ in lines:
        if not (t < cy < d and l <= x+a and r >= x+a+w and
                min(r, right)-max(l, left) > .4*(right-left)):
            continue
        # Only remove a short OCR prefix/suffix on the balloon side.
        text = split_token(raw, len(sample[2]), sign)
        if not text:
            continue
        fit = family_fit(engine, family, text, ref[sl], image[sl], sample, height,
                         allowed[sl], owned[sl])
        if fit:
            matches[text] = (raw, fit)
    if len(matches) == 1:
        text, (raw, fit) = matches.popitem()
        row = dict(text=text, box=[x, y, u, v], block_family=family, split_from=raw)
        accept(row, fit, image[sl], owned[sl])
        records.append(row)
