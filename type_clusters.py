"""Fit printed runs with multiple fused letters, narrow narration and repeated asides."""

import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import outline_retry as outline
import visual_qa as qa
from dialogue_type import horizontal
from vector_type import Fonts, cosine, normalize, partial_word


def caption_font(engine=None):
    """The library's narration face, or the bundled lookalike without one."""
    exact = getattr(getattr(engine, "search", None), "caption", None)
    return exact or fallback_caption()


@lru_cache(maxsize=1)
def fallback_caption():
    return Fonts(Path(__file__).parent / "models/Alata-Regular.ttf")


def components(guide, poly, h, mixed):
    mask = np.zeros_like(guide)
    cv2.fillConvexPoly(mask, poly, 1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (guide < 128).astype("uint8")
    )
    x, y, w, d, area = stats.T
    inside = np.bincount(labels[mask > 0], minlength=n)
    ok = (
        (inside >= 0.72 * area)
        & (x > 0)
        & (y > 0)
        & (x + w < guide.shape[1])
        & (y + d < len(guide))
        & (w < 2.9 * h)
        & (d < 1.35 * h)
    )
    ok[0] = False
    ids = list(
        np.flatnonzero(
            ok & (d > h * (0.39 if mixed else 0.47)) & (area > 0.022 * h * h)
        )
    )
    if len(ids) < 2:
        return
    # Use only aligned text islands. Exclude neighbouring hatched fragments.
    cap = np.median(d[ids])
    baseline = np.median((y + d)[ids])
    ids = sorted(
        (k for k in ids if abs(y[k] + d[k] - baseline) < 0.44 * cap), key=lambda k: x[k]
    )
    if len(ids) < 2:
        return
    # A downsampled crossbar can detach from its thin upright.
    groups = []
    if not mixed:
        fragments = np.flatnonzero(ok & (d >= 0.21 * cap) & (d <= 0.57 * cap))
        for top in fragments:
            if w[top] < 1.4 * d[top]:
                continue
            below = [
                k
                for k in fragments
                if w[k] < d[k]
                and abs(x[k] + 0.5 * w[k] - x[top] - 0.5 * w[top]) < 0.16 * cap
                and 0 < y[k] - y[top] - d[top] < 0.26 * cap
                and abs(y[k] + d[k] - baseline) < 0.2 * cap
            ]
            if len(below) == 1 and abs(y[top] + cap - baseline) < 0.18 * cap:
                groups.append([top, below[0]])

    for k in ids:
        parts = [k]
        if mixed and w[k] < 0.38 * cap:
            dots = np.flatnonzero(
                ok
                & (d < 0.36 * cap)
                & (area >= 4)
                & (abs(x + 0.5 * w - x[k] - 0.5 * w[k]) < 0.16 * cap)
                & (y + d < y[k])
                & (y + d > y[k] - 0.42 * cap)
            )
            if len(dots) == 1:
                parts.append(dots[0])
        groups.append(parts)
    groups.sort(key=lambda group: x[group[0]])
    indices = np.array([k for parts in groups for k in parts])
    ink = np.isin(labels, indices)
    rim = qa.grow(ink, 1) & (labels == 0)
    if not rim.any() or (guide[rim] > 155).mean() < 0.59:
        return
    return groups, (ink, labels, indices, area)


def assign(font, face, token, groups, sample, guide, mixed):
    """Score all monotone assignments, allowing up to three capitals per island."""
    labels = sample[1]
    paths = {0: (0, [])}
    for j, ids in enumerate(groups):
        mask = np.isin(labels, ids)
        x, y, w, h = cv2.boundingRect(mask.view("uint8"))
        sl = np.s_[y : y + h, x : x + w]
        target = np.where(mask[sl], 255 - guide[sl], 0).astype("f")
        remaining = len(groups) - j - 1
        choices = {}
        for pos, (total, path) in paths.items():
            for end in range(
                pos + 1, min(len(token) - remaining, pos + (1 if mixed else 3)) + 1
            ):
                part = token[pos:end]
                if mixed and (part in "ij") != (len(ids) == 2):
                    continue
                best = 0
                for variant in (
                    [part] if mixed else outline.variants(part, font.chars[face])
                ):
                    layout = font.shaped(face, variant)
                    if layout is None:
                        continue
                    tile = layout[0]
                    if (
                        not (0.32 if mixed else 0.55)
                        < w * len(tile) / (h * tile.shape[1])
                        < 1.65
                    ):
                        continue
                    raster = cv2.resize(
                        tile, (w, h), interpolation=cv2.INTER_AREA
                    ).astype("f")
                    best = max(
                        best, cosine(cv2.GaussianBlur(raster, (5, 5), 0.65), target)
                    )
                if best < 0.65:
                    continue
                value = total + best
                if end not in choices or choices[end][0] < value:
                    choices[end] = (value, path + [(part, ids)])
        paths = choices
        if not paths:
            return
    if len(token) in paths:
        total, path = paths[len(token)]
        return total / len(groups), path


def recover(engine, ref, image, lines, records, allowed, owned):
    rows = {(r["text"], *r["box"]): r for r in records}
    tried = set()
    for text, box, poly, h in sorted(lines, key=lambda l: -len(l[0])):
        key = (text, *box)
        row = rows.get(key, {})
        if (
            row.get("accepted")
            or row.get("reason") in ("protected", "neighbor")
            or not 12 <= h <= 58
        ):
            continue
        if not horizontal(poly) or partial_word(text, box, lines):
            continue
        mixed = any(c.islower() for c in text)
        if mixed and getattr(engine.search, "caption", None):
            # The exact face is set as whole words. Warping single letters
            # onto a soft scan is only needed for a lookalike.
            continue
        if not re.fullmatch(r"(?:\.\.\.)?[A-Za-z][A-Za-z ,]*[.,!?…-]*", text):
            continue
        token = "".join(c for c in (text if mixed else normalize(text)) if c.isalpha())
        if not 3 <= len(token) <= 20:
            continue
        x, y, u, v = box
        sl = np.s_[y:v, x:u]
        guide, out = ref[sl], image[sl]
        result = components(guide, poly, h, mixed)
        if not result:
            continue
        groups, sample = result
        ink = sample[0]
        if owned[sl][ink].any() or not allowed[sl][ink].all():
            continue
        repeated = (
            not mixed
            and 3 <= len(token) <= 5
            and any(
                t == text
                and 0.65 * h < abs(x - l) < 4 * h
                and abs(y - b) < 1.5 * h
                and 0.75 < h / size < 1.35
                for t, (l, b, _, _), _, size in lines
            )
        )
        if mixed:
            if len(groups) == len(token) + 1:
                # A vertical rule crossing a word space is artwork. Only
                # discard it at a known gap, never inside a word.
                gaps = [
                    sum(c.isalpha() for c in text[:j])
                    for j, c in enumerate(text)
                    if c == " "
                ]
                rects = [
                    cv2.boundingRect(np.isin(sample[1], part).view("uint8"))
                    for part in groups
                ]
                stray = [
                    j
                    for j in gaps
                    if 0 < j < len(groups) - 1
                    and (
                        rects[j][2] < 0.16 * h
                        or rects[j][0] < rects[j - 1][0] + rects[j - 1][2]
                        or rects[j][1] + rects[j][3]
                        > np.median([b + d for _, b, _, d in rects]) + 0.1 * h
                    )
                ]
                if len(stray) == 1:
                    groups.pop(stray[0])
                    ids = np.array([k for group in groups for k in group])
                    ink = np.isin(sample[1], ids)
                    sample = ink, sample[1], ids, sample[3]
            if len(groups) != len(token) or not any(
                any(c.islower() for c in t)
                and 0.65 * h < abs(y - b) < 2.5 * h
                and l < u
                and r > x
                and 0.7 < h / size < 1.4
                for t, (l, b, r, _), _, size in lines
            ):
                continue
            # The alternate is restricted to tightly condensed mixed-case captions.
            if (u - x) / len(token) > 0.83 * h:
                continue
            fonts = [(caption_font(engine), 0)]
        elif repeated:
            fonts = [(e.fonts, 0) for e, _ in engine.search.faces]
        elif (
            len(groups) < len(token) <= len(groups) + 4
            or any(len(group) > 1 for group in groups)
        ) and len(groups) >= 3:
            if row.get("block_family", engine.fonts.family) != engine.fonts.family:
                continue
            fonts = [(engine.fonts, f) for f in range(len(engine.fonts.faces))]
            # A strong whole-line fit may have failed only because one
            # letter split in the scan. Preserve its measured style.
            if (
                row.get("score", 0) >= 0.98
                and row.get("family") == engine.fonts.family
                and row.get("face") in engine.fonts.styles
                and row.get("reason") == "component"
            ):
                fonts = [(engine.fonts, engine.fonts.styles.index(row["face"]))]
        else:
            continue
        identity = (
            text,
            x + cv2.boundingRect(ink.view("uint8"))[0],
            y + cv2.boundingRect(ink.view("uint8"))[1],
            int(ink.sum()),
        )
        if identity in tried:
            continue
        tried.add(identity)
        ranked = []
        for font, face in fonts:
            score = assign(font, face, token, groups, sample, guide, mixed)
            if score and score[0] >= 0.79:
                ranked.append((*score, font, face))
        ranked.sort(key=lambda r: -r[0])
        proposals = []
        rim = (
            qa.grow(ink, max(2, round(0.14 * h)))
            & (guide > 178)
            & allowed[sl]
            & ~owned[sl]
        )
        clean = out.copy()
        clean[rim] = np.maximum(guide[rim], clean[rim])
        for _, parts, font, face in ranked[:5]:
            result = outline.stamp_group(
                font, face, parts, guide, sample[1], condensed=mixed
            )
            if not result or min(result[1]) < 0.935:
                continue
            checked = outline.evaluate(
                result, guide, sample, h, clean, allowed[sl], owned[sl]
            )
            if not checked:
                continue
            raster, info, take, metrics = checked
            proposal = clean.copy()
            proposal[take] = 255 - raster[take]
            original = qa.glyphs(guide, poly, h)
            if original and qa.lettering(guide, proposal, original, h)[0]:
                continue
            proposals.append((info, proposal, take, metrics, font, face))
        proposals.sort(key=lambda p: -p[0]["score"])
        if (
            not proposals
            or len(proposals) > 1
            and proposals[0][0]["score"] - proposals[1][0]["score"] < 0.008
        ):
            continue
        info, proposal, take, metrics, font, face = proposals[0]
        out[:] = proposal
        owned[sl] |= take
        if key not in rows:
            rows[key] = row
            records.append(row)
        row.pop("reason", None)
        row.update(
            info,
            text=text,
            box=list(box),
            accepted=True,
            family=font.family,
            face=font.styles[face],
            fitted_text=token,
            metrics=metrics,
            approximate_face=mixed,
        )
        row.setdefault("search", {})["decision"] = (
            "condensed" if mixed else "repeated" if repeated else "joined"
        )


def finish_edges(ref, image, lines, records, allowed, owned):
    """Clear scan halos on paper and antialias stair-stepped fallback edges."""
    fitted = {(r["text"], *r["box"]): r for r in records if r.get("accepted")}
    done = np.zeros_like(owned)
    for text, box, poly, h in lines:
        if not 12 <= h <= 54 or len(text) < 3 or not horizontal(poly):
            continue
        x, y, u, v = box
        sl = np.s_[y:v, x:u]
        guide, out = ref[sl], image[sl]
        row = fitted.get((text, *box))
        if row:
            # Padding outside an accepted glyph can still contain faint ink
            # from the source JPEG. Never erase dark print or a halftone.
            local = owned[sl] & (out < 128)
            if not local.any():
                continue
            edge = qa.grow(local, 4) & ~qa.grow(local, 1)
            paper = edge & ~owned[sl] & allowed[sl]
            if paper.sum() < 20 or (guide[paper] > 182).mean() < 0.97:
                continue
            scrub = paper & (guide > 180) & (out >= 180) & (out < 255)
            if scrub.any():
                out[scrub] = 255
                row["cleaned_paper"] = int(scrub.sum())
            continue
        result = components(guide, poly, h, False)
        if not result or not text.isupper():
            continue
        _, sample = result
        ink = sample[0]
        near = qa.grow(ink, 1) & (ink | (sample[1] == 0))
        if not allowed[sl][near].all() or (done[sl][near] | owned[sl][near]).any():
            continue
        # Require crushed edges and close agreement with the English shape.
        before = qa.lettering(guide, out, sample, h)[1]
        if (
            before["sharpness"] < 1.4
            and ((out[near] > 16) & (out[near] < 239)).mean() > 0.24
        ):
            continue
        if ((out[near] < 128) != (guide[near] < 128)).mean() > 0.24:
            continue
        # A harsh high-contrast edge can have almost no intermediate
        # coverage. Use the actual scan to put coverage back on that edge.
        from vector_type import edge_curve

        smooth = cv2.GaussianBlur(out, (3, 3), 0.48)
        blend = cv2.addWeighted(smooth, 0.30, edge_curve(1.65)[guide], 0.70, 0)
        candidate = out.copy()
        candidate[near] = blend[near]
        # Preserve every 50%-coverage decision, including counters.
        candidate[near & (out < 128)] = np.minimum(127, candidate[near & (out < 128)])
        candidate[near & (out >= 128)] = np.maximum(128, candidate[near & (out >= 128)])
        errors, metrics = qa.lettering(guide, candidate, sample, h)
        if (
            errors
            or not 0.9 <= metrics["weight"] <= 1.1
            or metrics["sharpness"] < 0.98
            or abs(metrics["sharpness"] - 1.15) > abs(before["sharpness"] - 1.15)
        ):
            continue
        out[near] = candidate[near]
        done[sl] |= near
