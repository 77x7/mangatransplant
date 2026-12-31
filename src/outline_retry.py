"""Recover small printed capitals and marks from font outlines, with bounded local alignment."""

import re

import cv2
import numpy as np

import bounded_fit
import native
import visual_qa as qa
from dialogue_type import horizontal
from scan_contours import isolate
from vector_type import check_fit, cosine, normalize, partial_word


_FIT_STEPS = np.array([0.09, 0.09, 0.13, 0.13, 0.14, 0.05, 0.06])
_FIT_EYE = np.diag(_FIT_STEPS)


def fit(tile, target, box):
    a, b, w, h = box
    rw, rh = tile.shape[::-1]

    def stamp(p, scale=3):
        x, y, sx, sy, skew, weight, _sigma = p
        sx, sy = sx / rw, sy / rh
        mat = np.float32([[sx, skew / rh, x - skew * 0.5], [0, sy, y]]) * scale
        mat[:, 2] += (scale - 1) / 2
        return native.draw_field(field, mat, target.shape, scale, -10, sy * scale, weight * scale + 0.5)

    binary = (tile >= 128).astype("uint8")
    field = cv2.distanceTransform(binary, 2, 5) - cv2.distanceTransform(
        1 - binary, 2, 5
    )
    target_f32 = target.astype("f")
    target_f = target_f32 / 255
    last = [None, None, None]

    def err(p):
        st = stamp(p)
        res = (cv2.GaussianBlur(st, (9, 9), p[-1]) - target_f).ravel()
        last[0], last[1], last[2] = p.tobytes(), st, res
        return res

    def jac(p):
        # Reuse the stamp and residual computed by err(p) right before jac(p),
        # and reuse the stamp for the sigma step (p[:6] unchanged).
        if last[0] == p.tobytes():
            st0, base = last[1], last[2]
        else:
            st0 = stamp(p)
            base = (cv2.GaussianBlur(st0, (9, 9), p[-1]) - target_f).ravel()
        cols = [(err(p + _FIT_EYE[k]) - base) / _FIT_STEPS[k] for k in range(6)]
        res6 = (cv2.GaussianBlur(st0, (9, 9), p[-1] + _FIT_STEPS[6]) - target_f).ravel()
        cols.append((res6 - base) / _FIT_STEPS[6])
        return np.stack(cols, 1)

    start = np.array([a, b, w, h, 0.0, 0.0, 1.0])
    bounds = np.array([2.0, 1.5, min(w * 0.23, 3), 1.8, h * 0.27, 0.6, 0.55])
    p = bounded_fit.solve(err, start, jac, start - bounds, start + bounds, scale=1.0, f_scale=0.15, most=12)
    out = stamp(p, 6)
    return cosine(cv2.GaussianBlur(out, (9, 9), p[-1]), target_f32), out, p


def align(a, target):
    a = a.astype("f")
    target_f = target.astype("f") / 255
    yy, xx = np.indices(a.shape).astype("f")
    dx = np.zeros_like(a)
    dy = dx.copy()
    for i in range(4):
        f = cv2.remap(a, xx + dx, yy + dy, cv2.INTER_CUBIC).clip(0, 1)
        b = cv2.GaussianBlur(f, (7, 7), 0.9)
        u, v = [cv2.Sobel(b, -1, p, 1 - p, ksize=3, scale=0.125) for p in (1, 0)]

        def avg(t):
            return cv2.GaussianBlur(t, (11, 11), 1.65)

        delta = target_f - b
        c, d, e = avg(u * u) + 0.006, avg(v * v) + 0.006, avg(u * v)
        du, dv = avg(u * delta), avg(v * delta)
        det = c * d - e * e
        dx += 0.55 * (d * du - e * dv) / det
        dy += 0.55 * (c * dv - e * du) / det
        size = np.maximum(1, np.hypot(dx, dy) / 0.85)
        dx /= size
        dy /= size
    return cv2.remap(a, xx + dx, yy + dy, cv2.INTER_CUBIC).clip(0, 1)


def variants(token, chars):
    # Some fonts have two sets of capitals, others have only uppercase I.
    options = token, token.upper(), token.lower() if token != "I" else token
    return [v for v in dict.fromkeys(options) if set(v) <= chars]


def stamp_group(font, face, parts, guide, labels, *, condensed=False):
    raster = np.zeros_like(guide)
    scores = []
    forms = []
    for token, ids in parts:
        mask = np.isin(labels, ids)
        x, y, w, h = cv2.boundingRect(mask.view("uint8"))
        sl = np.s_[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4]
        local = mask[sl]
        target = np.where(
            qa.grow(local, 2) & (local | (labels[sl] == 0)), 255 - guide[sl], 0
        ).astype("uint8")
        box = cv2.boundingRect(local.view("uint8"))
        choices = []
        for variant in [token] if condensed else variants(token, font.chars[face]):
            layout = font.shaped(face, variant)
            if layout is None:
                continue
            tile = layout[0]
            if (
                token != "-"
                and not (0.32 if condensed else 0.55)
                < w * len(tile) / (h * tile.shape[1])
                < 1.65
            ):
                continue
            score, alpha, params = fit(tile, target, box)
            choices.append((score, variant, alpha, params))
        if not choices:
            return
        score, variant, alpha, params = max(choices, key=lambda c: c[0])
        if score < 0.92:
            return
        # Register edges by less than a pixel. All coverage still comes from
        # the supersampled font, including thin strokes and enclosed paper.
        if token.isalpha() or token in "'.,-":
            alpha = align(alpha, target)
        if ((raster[sl] > 127) & (alpha > 0.5)).any():
            return
        raster[sl] = np.maximum(raster[sl], np.rint(alpha * 255).astype("uint8"))
        scores.append(round(float(score), 5))
        forms.append(variant)
    return raster, scores, "".join(forms)


def letters(text, sample):
    token = re.sub("[^A-Za-z]", "", normalize(text))
    if not token:
        return
    _, labels, ids, _ = sample
    rects = {k: cv2.boundingRect((labels == k).view("uint8")) for k in ids}
    order = sorted(ids, key=lambda k: rects[k][0])
    groups = list(token)
    if len(order) == len(token) - 1:
        widths = [rects[k][2] for k in order]
        j = int(np.argmax(widths))
        if widths[j] < 1.45 * np.median(widths):
            return
        groups[j : j + 2] = [token[j : j + 2]]
    if len(order) == len(groups):
        return [(t, [k]) for t, k in zip(groups, order)]


def evaluate(result, guide, sample, height, out, allowed, owned):
    if not result:
        return
    raster, scores, forms = result
    for bias in (0, -16, 16, -28, 28, -44, 44, -60, 60):
        coverage = raster.copy()
        edge = (raster > 0) & (raster < 255)
        coverage[edge] = np.clip(raster[edge].astype(int) + bias, 0, 255)
        checked = validate(
            (coverage, scores, forms), guide, sample, height, out, allowed, owned
        )
        if checked:
            return checked
    # Preserve narrow gaps when the scan and the printed outline disagree
    # only on the antialiased boundary. Never modify a solid core.
    for tolerance in (32, 56, 80):
        coverage = raster.copy()
        coverage[(raster >= 128) & (raster < 128 + tolerance) & ~sample[0]] = 114
        coverage[(raster < 128) & (raster >= 128 - tolerance) & sample[0]] = 141
        checked = validate(
            (coverage, scores, forms), guide, sample, height, out, allowed, owned
        )
        if checked:
            return checked

    # Some narrow curved strokes fall just below 50% after scanning.
    # Only adjust the boundary if the guide shows a near-threshold valley
    # and this is within one pixel of both paper and ink in the outline.
    draw = raster >= 128
    edge = (
        (guide >= 128)
        & (guide <= 145)
        & draw
        & qa.grow(~draw, 1)
        & qa.grow(sample[0], 1)
    )
    if edge.any():
        hinted = raster.copy()
        hinted[edge] = 127
        return validate(
            (hinted, scores, forms), guide, sample, height, out, allowed, owned
        )


def validate(result, guide, sample, height, out, allowed, owned):
    if not result:
        return
    raster, scores, forms = result
    target = np.where(
        qa.grow(sample[0], 2) & ((sample[1] == 0) | sample[0]), 255 - guide, 0
    ).astype("f")
    score = max(
        cosine(cv2.GaussianBlur(raster.astype("f"), (0, 0), sigma), target)
        for sigma in (0.65, 0.85, 1.0, 1.25, 1.5)
    )
    if score < 0.975:
        return
    info = {"score": round(float(score), 5), "glyphs": forms, "outline_scores": scores}
    reason, take, metrics = check_fit(
        raster, info, guide, out, sample, height, allowed, owned, True, word_edges=True
    )
    if reason:
        return
    return raster, info, take, metrics


def fit_letters(
    engine, text, guide, out, poly, height, allowed, owned, row, anchor=None
):
    if (
        not re.fullmatch(r"[A-Z .!?,’'\-]+", text)
        or not 2 <= sum(c.isalpha() for c in text) <= 20
    ):
        return
    sample = isolate(guide, poly, height, sum(c.isalpha() for c in text))
    # An interleaved piece of panel ink may be wider than any actual
    # letter, or sit entirely below the cap line. Exclude just that island.
    count = sum(c.isalpha() for c in text)
    # A detached exclamation stem or question hook may be as tall as
    # a capital. Leave it for the punctuation fit only if its dot exists.
    if sample and len(sample[2]) == count + 1 and text.endswith(("!", "?")):
        _, lab, ids, areas = sample
        stem = max(ids, key=lambda k: np.where(lab == k)[1].mean())
        x, y, w, h = cv2.boundingRect((lab == stem).view("uint8"))
        other = qa.glyphs(guide, poly, height)
        if other:
            for k in other[2]:
                if k in ids:
                    continue
                a, b, c, d = cv2.boundingRect((lab == k).view("uint8"))
                if (
                    b >= y + h
                    and b - y - h < 0.28 * height
                    and d < 0.38 * height
                    and abs(a + c / 2 - x) < 0.28 * height
                ):
                    ids = ids[ids != stem]
                    sample = (np.isin(lab, ids), lab, ids, areas)
                    break
    if sample and count >= 4 and len(sample[2]) == count + 1:
        _, lab, ids, areas = sample
        boxes = np.array([cv2.boundingRect((lab == k).view("uint8")) for k in ids])
        _, tops, _widths, heights = boxes.T
        centers = tops + heights / 2
        cap = np.median(heights)
        outlier = (heights > 1.55 * cap) | (
            abs(centers - np.median(centers)) > 0.45 * cap
        )
        if outlier.sum() == 1:
            ids = ids[~outlier]
            sample = (np.isin(lab, ids), lab, ids, areas)
    if not sample or owned[sample[0]].any() or not allowed[sample[0]].all():
        return
    parts = letters(text, sample)
    if not parts:
        return
    # Rank styles using the complete printed word before fitting individual glyphs.
    ink = sample[0]
    box = cv2.boundingRect(ink.view("uint8"))
    target = np.where(qa.grow(ink, 2), 255 - guide, 0).astype("uint8")
    token = re.sub("[^a-zA-Z ]", "", normalize(text)).strip()
    if not token:
        return
    if not engine.try_forms and not any(engine.preferences):
        token = token.upper()
    result = engine.fit(token, target, box, 0, 0.055, ink)
    if (not result or result[1]["score"] < 0.82) and len(parts) >= 4:
        # A punctuation gap can ruin the word's overall aspect ratio.
        # Rank styles on independent component boxes with equal votes.
        ranked = []
        for face in range(len(engine.fonts.faces)):
            votes = []
            for part, ids in parts:
                k = ids[0]
                mask = sample[1] == k
                l, b, w, h = cv2.boundingRect(mask.view("uint8"))
                target_part = np.where(mask, 255 - guide, 0)[
                    b : b + h, l : l + w
                ].astype("f")
                values = []
                for variant in variants(part, engine.fonts.chars[face]):
                    layout = engine.fonts.shaped(face, variant)
                    if layout is None:
                        continue
                    tile = cv2.resize(layout[0], (w, h), interpolation=cv2.INTER_AREA)
                    values.append(cosine(tile.astype("f"), target_part))
                votes.append(max(values, default=0))
            ranked.append((float(np.mean(votes)), face))
        ranked.sort(reverse=True)
        if ranked[0][0] >= 0.83 and (
            len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.008
        ):
            anchor = engine.fonts.styles[ranked[0][1]]
    if not result or result[1]["score"] < 0.82:
        # Punctuation gaps can spoil a full word fit. Choose a style only
        # from independently fitted letters in the same dialogue block.
        if not anchor:
            return
        face = engine.fonts.styles.index(anchor)
    else:
        face = engine.fonts.styles.index(result[1]["face"])
    rendered = stamp_group(engine.fonts, face, parts, guide, sample[1])
    # Clear only corroborated paper around strokes before the neighbour check.
    rim = qa.grow(ink, max(2, round(0.16 * height))) & (guide > 176) & allowed & ~owned
    clean = out.copy()
    clean[rim] = np.maximum(clean[rim], guide[rim])
    checked = evaluate(rendered, guide, sample, height, clean, allowed, owned)
    if checked is None and "Italic" in engine.fonts.styles[face]:
        for other, style in enumerate(engine.fonts.styles):
            if other == face or "Italic" not in style:
                continue
            alt = stamp_group(engine.fonts, other, parts, guide, sample[1])
            checked = evaluate(alt, guide, sample, height, clean, allowed, owned)
            if checked:
                face = other
                break
    if checked is None:
        return
    raster, info, take, metrics = checked
    if any(
        (c["family"], c["face"]) != (engine.fonts.family, engine.fonts.styles[face])
        and c["intact"]
        and not c.get("rejected")
        and c["score"] + 0.008 > info["score"]
        for c in row.get("search", {}).get("candidates", [])
    ):
        return
    proposal = clean
    proposal[take] = 255 - raster[take]
    original = qa.glyphs(guide, poly, height)
    if original and qa.lettering(guide, proposal, original, height)[0]:
        return
    out[:] = proposal
    owned |= take
    row.pop("reason", None)
    row.update(
        info,
        accepted=True,
        metrics=metrics,
        face=engine.fonts.styles[face],
        family=engine.fonts.family,
        fitted_text="".join(c for c in text if c.isalpha()),
    )
    row.setdefault("search", {})["decision"] = "outline-retry"
    return True


def recover(engine, ref, image, lines, records, allowed, owned):
    inventory = {
        (e.fonts.family, e.fonts.styles[0]): e
        for e, _ in getattr(engine.search, "faces", [])
    }
    available = {(engine.fonts.family, style): engine for style in engine.fonts.styles}
    available.update(inventory)
    by_key = {(r["text"], *r["box"]): r for r in records}
    from dialogue_type import neighbours

    pending = sorted(lines, key=lambda l: -len(l[0]))

    def attempt(item, anchor=None):
        text, box, poly, height = item
        if (
            not 14 <= height <= 48
            or not horizontal(poly)
            or partial_word(text, box, lines)
        ):
            return
        key = (text, *box)
        row = by_key.get(key, {"text": text, "box": box})
        if row.get("accepted") or row.get("reason") in ("protected", "neighbor"):
            return
        x, y, u, v = box
        sl = np.s_[y:v, x:u]
        # Use the same proof thresholds for all families. Short words need
        # independent block evidence to introduce a non-default face.
        candidates = row.get("search", {}).get("candidates", [])
        choices = {}
        family = row.get("block_family")
        if not family or family == engine.fonts.family:
            choices[engine] = None
        for (name, style), e in inventory.items():
            if family == name and family != engine.fonts.family:
                choices[e] = None
        if sum(c.isalpha() for c in text) >= 4:
            # Flexible per-letter fitting can make unrelated faces converge.
            # Require an independent whole-word lead before adding a family.
            scores = {}
            for c in candidates:
                face = c["family"], c["face"]
                scores[face] = max(scores.get(face, 0), c["score"])
            if scores:
                best = max(scores, key=scores.get)
                runner = max(
                    [row["search"].get("baseline") or 0]
                    + [score for face, score in scores.items() if face != best]
                )
                if (
                    best in inventory
                    and scores[best] >= 0.96
                    and scores[best] - runner >= 0.008
                ):
                    choices[inventory[best]] = None
        if anchor:
            choices[available[anchor]] = anchor[1]
        proposals = []
        for e, style in choices.items():
            trial = dict(row, search=dict(row.get("search", {})))
            output, claim = image[sl].copy(), owned[sl].copy()
            if fit_letters(
                e, text, ref[sl], output, poly, height, allowed[sl], claim, trial, style
            ):
                proposals.append((trial, output, claim))
        if not proposals:
            return
        proposals.sort(key=lambda p: -p[0]["score"])
        trial, output, claim = proposals[0]
        if len(proposals) > 1 and trial["score"] - proposals[1][0]["score"] < 0.008:
            return
        image[sl], owned[sl] = output, claim
        row.pop("reason", None)
        row.update(trial)
        if key not in by_key:
            records.append(row)
            by_key[key] = row

    # Give independently supported fits priority. Freeze their votes before
    # the second pass so an anchor-dependent recovery cannot cascade.
    for item in pending:
        attempt(item)

    anchors = [
        (by_key[t, *b], h)
        for t, b, p, h in pending
        if by_key.get((t, *b), {}).get("accepted")
        and (by_key[t, *b].get("family"), by_key[t, *b].get("face")) in available
        and by_key[t, *b]["score"] >= 0.975
        and horizontal(p)
    ]
    for item in pending:
        t, b, _p, h = item
        if by_key.get((t, *b), {}).get("accepted"):
            continue
        nearby = neighbours(b, h, anchors, ref, reach=4.5)
        faces = {(r["family"], r["face"]) for r in nearby}
        anchor = (
            next(iter(faces))
            if len({tuple(r["box"]) for r in nearby}) >= 2 and len(faces) == 1
            else None
        )
        if anchor:
            attempt(item, anchor)


def mark_parts(text, sample, owned, height):
    """Map punctuation only when its position and component count agree."""
    _ink, labels, ids, areas = sample
    parts = []
    rect = {k: cv2.boundingRect((labels == k).view("uint8")) for k in ids}
    claimed = [k for k in ids if owned[labels == k].all()]
    if not claimed:
        return []
    pending = [k for k in ids if not owned[labels == k].any()]
    left = min(rect[k][0] for k in claimed)
    right = max(rect[k][0] + rect[k][2] for k in claimed)
    cap = np.median([rect[k][3] for k in claimed])
    if cap < 0.45 * height:
        return []
    baseline = np.median([rect[k][1] + rect[k][3] for k in claimed])
    for side, match in [
        ("left", re.match(r"[.]+", text)),
        ("right", re.search(r"[.!?,\-]+$", text)),
    ]:
        if not match:
            continue
        marks = match[0]
        pool = []
        for k in pending:
            x, y, w, h = rect[k]
            if side == "left" and x + w > left + 0.12 * cap:
                continue
            if side == "right" and x < right - 0.3 * cap:
                continue
            if abs(y + h - baseline) > 0.38 * cap and h < 0.4 * cap and marks != "-":
                continue
            if w > 1.15 * cap or h > 1.35 * cap:
                continue
            pool.append(k)
        pool.sort(key=lambda k: rect[k][0])
        if (
            marks == ".."
            and len(pool) == 3
            and np.ptp([rect[k][1] + rect[k][3] for k in pool]) <= 0.15 * cap
        ):
            # Lens may clip one dot at the edge of a tile.
            gaps = np.diff([rect[k][0] + 0.5 * rect[k][2] for k in pool])
            if min(gaps) > 0.2 * cap and max(gaps) < 1.5 * min(gaps):
                marks = "..."
        # Screen dots can cross the OCR polygon. Accept only a unique
        # evenly spaced group of three equally sized dots on the baseline.
        if marks == "..." and 3 < len(pool) <= 7:
            triples = []
            for start in range(len(pool) - 2):
                triple = pool[start : start + 3]
                gaps = np.diff([rect[k][0] + 0.5 * rect[k][2] for k in triple])
                sizes = [areas[k] for k in triple]
                if (
                    min(gaps) > 0.19 * cap
                    and max(gaps) < 1.35 * min(gaps)
                    and max(sizes) < 1.65 * min(sizes)
                    and np.ptp([rect[k][1] + 0.5 * rect[k][3] for k in triple])
                    < 0.10 * cap
                    and max(abs(rect[k][1] + rect[k][3] - baseline) for k in triple)
                    < 0.18 * cap
                ):
                    triples.append(triple)
            if len(triples) == 1:
                pool = triples[0]
        if len(pool) != len(marks) + marks.count("!") + marks.count("?"):
            continue
        candidate = []
        for c in marks:
            group = pool[:2] if c in "!?" else pool[:1]
            pool = pool[len(group) :]
            x, y, w, h = cv2.boundingRect(np.isin(labels, group).view("uint8"))
            if c in "!?" and (
                h < 0.65 * cap or min(rect[k][3] for k in group) > 0.45 * cap
            ):
                break
            if c == "-" and (
                w < 1.6 * h or abs(y + 0.5 * h - baseline + 0.5 * cap) > 0.25 * cap
            ):
                break
            if c in ".," and (
                w > 0.5 * cap or h > 0.6 * cap or abs(y + h - baseline) > 0.24 * cap
            ):
                break
            candidate.append((c, group))
        if len(candidate) == len(marks):
            parts.extend(candidate)
    # Interior punctuation has two independent positional anchors. Require
    # one tall component per printed letter and a unique, unclaimed gap.
    ordered = sorted(rect[k] for k in claimed if rect[k][3] > 0.55 * cap)
    if len(ordered) == sum(c.isalpha() for c in text):
        for match in re.finditer(r"(?<=[A-Z])(-|,|\.\.\.)(?= *[A-Z])", text):
            before = sum(c.isalpha() for c in text[: match.start()])
            mark = match[0]
            lx, _, lw, _ = ordered[before - 1]
            rx, _, rw, _ = ordered[before]
            gap = sorted(
                (
                    k
                    for k in pending
                    if lx + lw / 2 < rect[k][0] + rect[k][2] / 2 < rx + rw / 2
                ),
                key=lambda k: rect[k][0],
            )
            if len(gap) != len(mark):
                continue
            if mark == "-":
                _, y, w, h = rect[gap[0]]
                if (
                    w <= 1.6 * h
                    or abs(y + 0.5 * h - baseline + 0.5 * cap) >= 0.23 * cap
                ):
                    continue
            else:
                if any(
                    w > 0.5 * cap or h > 0.6 * cap or abs(y + h - baseline) > 0.24 * cap
                    for _, y, w, h in (rect[k] for k in gap)
                ):
                    continue
                if mark == "...":
                    gaps = np.diff([rect[k][0] + 0.5 * rect[k][2] for k in gap])
                    sizes = [areas[k] for k in gap]
                    if (
                        min(gaps) <= 0.19 * cap
                        or max(gaps) >= 1.35 * min(gaps)
                        or max(sizes) >= 1.65 * min(sizes)
                        or np.ptp([rect[k][1] + 0.5 * rect[k][3] for k in gap])
                        >= 0.1 * cap
                    ):
                        continue
            parts.extend((c, [k]) for c, k in zip(mark, gap))
    if text.count("'") == 1:
        apostrophes = [
            k
            for k in pending
            if left < rect[k][0] < right
            and rect[k][3] < 0.48 * cap
            and abs(rect[k][1] - baseline + cap) < 0.22 * cap
        ]
        if len(apostrophes) == 1:
            parts.append(("'", apostrophes))
    return parts


def finish_marks(engine, ref, image, lines, records, allowed, owned):
    geometry = {(t, *box): (p, h) for t, box, p, h in lines}
    for row in records:
        if not row["accepted"]:
            continue
        text = row["text"]
        geo = geometry.get((text, *row["box"]))
        if not geo:
            continue
        poly, height = geo
        if not horizontal(poly):
            continue
        x, y, u, v = row["box"]
        sl = np.s_[y:v, x:u]
        guide, out = ref[sl], image[sl]
        sample = qa.glyphs(guide, poly, height)
        if not sample:
            continue
        ink, labels, ids, areas = sample
        if not owned[sl][ink].all() and re.search(r"[^A-Za-z0-9 ]", text):
            engines = (
                [engine]
                if row["family"] == engine.fonts.family
                else [
                    e for e, _ in engine.search.faces if e.fonts.family == row["family"]
                ]
            )
            if row.get("approximate_face") or row.get("caption_face"):
                from types import SimpleNamespace

                from type_clusters import caption_font

                engines = [SimpleNamespace(fonts=caption_font(engine))]
            parts = mark_parts(
                text.replace("…", "...").replace("’", "'"), sample, owned[sl], height
            )
            for e in engines:
                if not parts or row["face"] not in e.fonts.styles:
                    continue
                face = e.fonts.styles.index(row["face"])
                indices = np.array([k for _, group in parts for k in group])
                sub = np.isin(labels, indices), labels, indices, areas
                result = stamp_group(e.fonts, face, parts, guide, labels)
                if not result:
                    continue
                # Previously fitted white padding may touch the new mark.
                # Its bytes must remain identical. Never share ink or an
                # externally protected pixel, even on a one-pixel overlap.
                fixed = owned[sl]
                exclusive = fixed & ((out < 215) | (result[0] > 50) | (guide < 155))
                checked = evaluate(
                    result, guide, sub, height, out, allowed[sl], exclusive
                )
                if not checked:
                    continue
                raster, info, take, _metrics = checked
                proposal = out.copy()
                proposal[take] = 255 - raster[take]
                proposal[fixed] = out[fixed]
                errors, local = qa.lettering(guide, proposal, sub, height)
                if errors or not 0.90 <= local["weight"] <= 1.10:
                    continue
                errors, full = qa.lettering(guide, proposal, sample, height)
                if errors or not 0.90 <= full["weight"] <= 1.10:
                    continue
                out[take] = proposal[take]
                owned[sl] |= take
                row["fitted_marks"] = info
                row["metrics"] = full
                break
        row["unfitted_components"] = sum(not owned[sl][labels == k].all() for k in ids)


def unconfirmed_characters(row):
    """Account for transcription separately from pixel coverage and OCR segmentation."""
    from collections import Counter

    def symbols(text):
        return Counter(
            text.upper().replace("’", "'").replace("…", "...").replace(" ", "")
        )

    glyphs = row.get("glyphs") or "".join(
        run.get("glyphs", "")
        for run in row.get("runs", [])
        if run.get("source") != "scan"
    )
    glyphs += row.get("fitted_marks", {}).get("glyphs", "")
    return dict(symbols(row["text"]) - symbols(glyphs))
