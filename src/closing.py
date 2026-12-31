"""The drawing where English prints its closing plate, such as "To be continued!".

English shows nothing of it. The sharp source shows all but its own closing words, so its print
is taken as it is. Only what its letters cover is drawn anew from the strokes around them.
"""
import os
from pathlib import Path

import cv2
import numpy as np

import visual_qa as qa

MODEL = os.environ.get("CLOSING_MODEL", str(Path.home() / ".cache/torch/hub/checkpoints/big-lama.pt"))
_NET = {}


def plate_lines(shape, lines):
    """Indices of the lines on the English closing plate. It is often read in pieces."""
    import transplant

    low = [i for i, r in enumerate(lines) if r[1][1] > 0.85 * shape[0]]
    found = {i for i in low if transplant.END_PLATE.search(lines[i][0])}
    for i in low:
        x, y, u, v = lines[i][1]
        row = [k for k in low if min(v, lines[k][1][3]) - max(y, lines[k][1][1]) > 0.6 * min(v - y, lines[k][1][3] - lines[k][1][1])]
        row.sort(key=lambda k: lines[k][1][0])
        for a in range(len(row)):
            for b in range(a + 1, len(row) + 1):
                part = row[a:b]
                # The same words can be read twice. Those pieces lie on each other and make no sentence.
                near = all(-0.5 * (v - y) < lines[q][1][0] - lines[p][1][2] < 1.5 * (v - y) for p, q in zip(part, part[1:]))
                if near and transplant.END_PLATE.search(" ".join(lines[k][0] for k in part)):
                    found |= set(part)
                    break
    # Whatever else was read inside the words is a piece of them.
    for i in low:
        x, y, u, v = lines[i][1]
        cx, cy = (x + u) / 2, (y + v) / 2
        if any(a - 5 < cx < c + 5 and b - 5 < cy < d + 5 for a, b, c, d in (lines[k][1] for k in list(found))):
            found.add(i)
    return found


def zone(shape, lines, side=3.2, top=1.4):
    """The English closing plate and a little around it, down to the edge of the page.

    Its own frame is less than two letter heights beside the words.
    """
    out = np.zeros(shape, bool)
    for i in plate_lines(shape, lines):
        (x, y, u, v), h = lines[i][1], lines[i][3]
        out[max(0, round(y - top * h)) :, max(0, round(x - side * h)) : round(u + side * h)] = True
    return out


def lettering(source, rows, near):
    """Foreign closing words and teasers with their keyline, where they touch the area near."""
    out = np.zeros(source.shape, bool)
    for r in rows:
        x, y, u, v = (round(k) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        m = round(0.3 * r["h"])
        box = np.s_[max(0, y - m) : v + m, max(0, x - m) : u + m]
        if y < 0.85 * len(source) or not near[box].any():
            continue
        part = source[box]
        core = np.zeros(part.shape, "uint8")
        # Dark letters in a white keyline, or white letters in a dark one. Strokes are bold.
        for ink in (part < 128, part > 128):
            n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
            a, b, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
            inside = (a > 0) & (b > 0) & (a + w < part.shape[1]) & (b + h < part.shape[0])
            # A dark shape of the drawing can stand right beside the word.
            left = x - max(0, x - m)
            inside &= (a + w / 2 > left) & (a + w / 2 < left + (u - x))
            inside[0] = False
            core |= (inside & (h > 0.15 * r["h"]))[labels].astype("uint8")
        # Drawn lines can touch a letter, so the middle of the line always counts.
        core[m + round(0.1 * r["h"]) : -m - round(0.1 * r["h"]), m : -m] |= (
            cv2.morphologyEx((part < 128).astype("uint8"), cv2.MORPH_OPEN, np.ones((4, 4), "uint8"))
            [m + round(0.1 * r["h"]) : -m - round(0.1 * r["h"]), m : -m])
        k = max(3, round(0.35 * r["h"]))
        whole = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((k, k), "uint8"))
        hole = qa.grow(whole > 0, max(5, round(0.25 * r["h"])))
        # A wider keyline leaves a thin ring around that.
        a, b = max(0, x - 2 * m), max(0, y - 2 * m)
        wide = np.zeros(source[b : v + 2 * m, a : u + 2 * m].shape, bool)
        top, left = max(0, y - m) - b, max(0, x - m) - a
        wide[top : top + hole.shape[0], left : left + hole.shape[1]] = hole
        part, band = source[b : v + 2 * m, a : u + 2 * m], qa.grow(wide, round(0.5 * r["h"]))
        for ink in (part >= 128, part < 128):
            n, labels = cv2.connectedComponents((ink & ~wide).astype("uint8"))
            size = np.bincount(labels.ravel(), minlength=n)
            ring = np.bincount(labels[band], minlength=n) == size
            ring &= np.bincount(labels[qa.grow(wide, 1)], minlength=n) > 0.15 * size
            ys, xs = np.indices(labels.shape)
            middle = np.bincount(labels.ravel(), xs.ravel(), n) / np.maximum(size, 1) + a
            ring &= (middle > x) & (middle < u)
            ring[0] = False
            wide |= qa.grow(ring[labels], 2)
        out[b : v + 2 * m, a : u + 2 * m] |= wide
    return out


def cut_effect(page, source, near):
    """What the English plate hides of a foreign effect which was taken away above it.

    page is the finished drawing above near, source still has the whole effect. Returns the area.
    """
    out = np.zeros(source.shape, bool)
    if not near.any():
        return out
    x, y, w, h = cv2.boundingRect(near.astype("uint8"))
    top, left, right = max(0, y - 6 * h), max(0, x - h), min(source.shape[1], x + w + h)
    sl = np.s_[top : y + h, left:right]
    part, under = source[sl], near[sl]
    gone = cv2.absdiff(page[sl], part) > 40
    # What was taken away can end a little above the plate already.
    brim = cv2.dilate(near.astype("uint8"), np.ones((2 * h // 5 * 2 + 1, 1), "uint8"))[sl] > 0
    for ink in (part > 170, part < 85):  # White letters on black, or black ones on white.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
        size, below = stats[:, 4], np.bincount(labels[under], minlength=n)
        above = np.maximum(1, size - below)
        lost = np.bincount(labels[gone & ~under], minlength=n)
        away = (size - below >= 200) & (lost >= 0.7 * above)
        away[0] = False
        # Its other letters can end above the plate, but share the outline.
        for group in effects(away[labels], round(0.3 * h)):
            if (below[np.unique(labels[group])] >= 20).any():
                out[sl] |= with_rim(group, ink) & brim
    return out


def effects(letters, gap):
    """Letters which stand together, each word as a mask."""
    n, labels = cv2.connectedComponents(cv2.dilate(letters.astype("uint8"), np.ones((gap, gap), "uint8")))
    return [letters & (labels == k) for k in range(1, n)]


def with_rim(letters, ink):
    """The letters of an effect with their outline and the rim of the letters' own tone round that.

    Lines of the drawing can end in that rim, so it is measured and not taken as one shape.
    """
    x, y, w, h = cv2.boundingRect(letters.astype("uint8"))
    m = round(0.15 * h)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((~ink).astype("uint8"))
    touch = np.bincount(labels[qa.grow(letters, 3) & ~letters], minlength=n)
    a, b, c, d = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    outline = (touch > 0) & (a >= x - m) & (b >= y - m) & (a + c <= x + w + m) & (b + d <= y + h + m)
    outline[0] = False
    edge = cv2.findContours((letters | outline[labels]).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    whole = cv2.drawContours(np.zeros(ink.shape, "uint8"), edge, -1, 1, cv2.FILLED) > 0
    if not outline.any():
        return qa.grow(whole, 2)
    away = cv2.distanceTransform((~whole).astype("uint8"), cv2.DIST_L2, 5)
    share = [ink[(away > k) & (away <= k + 1)].mean() for k in range(20)]
    return away <= next((k for k in range(2, 20) if share[k] < 0.3), 2) + 1


def without_traces(page, source, ref, hidden):
    """page without the dim outlines of removed lettering in what the scan shows as plain black.

    hidden marks its closing strip, behind which only our own page around a trace can tell.
    """
    black = (cv2.dilate(np.clip(ref, 0, 255).astype("uint8"), np.ones((5, 5), "uint8")) < 16) & ~hidden
    ours = qa.grow(cv2.absdiff(page, source) > 60, 4)
    dim = hidden & (cv2.GaussianBlur(page.astype("f"), (0, 0), 8) < 14) & (page < 40)
    return np.where(ours & (black & (page < 80) | dim), 0, page).astype("uint8")


def strokes(light, ink):
    """The straight thin strokes of a mask: (upper end, lower end, direction, width) of each.

    ink runs from 0 to 1. Its sum tells the width, which the mask of a line two pixels wide does not.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(light.astype("uint8"))
    found = []
    for k in range(1, n):
        x, y, w, h, size = (int(c) for c in stats[k])
        long = float(np.hypot(w, h))
        if long < 24 or size > 7 * long:
            continue
        ys, xs = np.nonzero(labels[y : y + h, x : x + w] == k)
        points = np.stack([xs + x, ys + y], 1).astype("f")
        dx, dy, cx, cy = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        if dy < 0 or dy == 0 and dx < 0:
            dx, dy = -dx, -dy
        along = (points - (cx, cy)) @ (dx, dy)
        off = np.abs((points - (cx, cy)) @ (-dy, dx))
        if np.percentile(off, 95) > 3.5:
            continue
        way = np.array([dx, dy])
        found.append((np.array([cx, cy]) + along.min() * way, np.array([cx, cy]) + along.max() * way, way,
                      float(ink[y : y + h, x : x + w][cv2.dilate((labels[y : y + h, x : x + w] == k).astype("uint8"), np.ones((3, 3), "uint8")) > 0].sum()) / long))
    return found


def joined_lines(page, area, reach=90):
    """page with the straight lines which break off in the area drawn through to where they go on.

    Neither edition shows them where each has its closing words, but both ends lie on one line.
    """
    out = page.copy()
    ys, xs = np.nonzero(area)
    if not len(xs):
        return out
    box = np.s_[max(0, ys.min() - 160) : ys.max() + 160, max(0, xs.min() - 160) : xs.max() + 160]
    here, inside = page[box], area[box]
    ground = cv2.GaussianBlur(here.astype("f"), (0, 0), 6)
    for ink, even in (((here > 90), ground < 75), ((here < 165), ground > 180)):
        own = strokes(ink & even, here / 255.0 if ink[even].size and ground[even].mean() < 128 else 1 - here / 255.0)
        for a in own:
            best = None
            for b in own:
                gap = b[0] - a[1]
                length = float(np.hypot(*gap))
                if b is a or not 3 < length < reach or gap @ a[2] < 0.97 * length:
                    continue
                side = lambda p, q, way: abs(float((p - q) @ np.array([-way[1], way[0]])))
                if a[2] @ b[2] > 0.9985 and side(b[0], a[1], a[2]) < 2.2 and side(a[1], b[0], b[2]) < 2.2:
                    best = min(best or (1e9,), (length, tuple(a[1]), tuple(b[0]), a[3], b[3]))
            if best is None:
                continue
            _, p, q, thick, thin = best
            p, q = np.array(p) - 2 * a[2], np.array(q) + 2 * a[2]
            side = np.array([-a[2][1], a[2][0]])
            corners = np.array([p - side * thick / 2, p + side * thick / 2, q + side * thin / 2, q - side * thin / 2]) + 0.5
            big = np.zeros((8 * here.shape[0], 8 * here.shape[1]), "uint8")
            cv2.fillConvexPoly(big, np.round(8 * corners).astype("int32"), 255)
            line = cv2.resize(big, here.shape[::-1], interpolation=cv2.INTER_AREA)
            if not (line > 128).any():
                continue
            if inside[line > 128].mean() < 0.8 or ink[(line > 128)].mean() > 0.5:
                continue
            blank = np.abs(here.astype("f") - (0 if ground[line > 128].mean() < 128 else 255)) < 40
            if blank[line > 128].mean() < 0.6:
                continue  # Something else is drawn there.
            share = line / 255.0
            tone = 255 if ground[line > 128].mean() < 128 else 0
            drawn = np.rint(out[box] * (1 - share) + tone * share).astype("uint8")
            out[box] = np.maximum(out[box], drawn) if tone else np.minimum(out[box], drawn)
    return out


def strip_of(ref, lines, rim=7):
    """Where the black closing strip of the English scan lies, with its words and its rim."""
    out = np.zeros(ref.shape, bool)
    # On a dark drawing everything around the strip is dark as well. Only the strip itself is evenly black.
    even = cv2.dilate(np.clip(ref, 0, 255).astype("uint8"), np.ones((3, 3), "uint8")) < 30
    loose, tight = (cv2.connectedComponents(dark.astype("uint8")) for dark in (ref < 80, even))
    for i in plate_lines(ref.shape, lines):
        x, y, u, v = (max(0, int(c)) for c in lines[i][1])
        found = []
        for n, labels in (loose, tight):
            inside = np.bincount(labels[y:v, x:u].ravel(), minlength=n)
            inside[0] = 0
            if not inside.any():
                continue
            strip = (labels == inside.argmax()).astype("uint8")
            outlines, _ = cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(strip, outlines, -1, 1, -1)
            # A drawn line can touch the strip. It is thin, and the strip is not.
            found.append(cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((21, 21), "uint8")) > 0)
        if len(found) == 2 and found[0].sum() > 3 * found[1].sum() and found[1][y:v, x:u].mean() > 0.8:
            found[0] = qa.grow(found[1], 1)
        if found:
            out |= qa.grow(found[0], rim)
    return out


def without_strip_of(ref, lines):
    """The English scan with paper where its black closing strip lies. Around that it still shows the drawing."""
    return np.where(strip_of(ref, lines), 255, np.clip(ref, 0, 255)).astype("uint8")


def whole_letters(source, letters, size):
    """The mask with all of every letter which it covers in part. The first one of a slanted line reaches out of its box.

    size is the height of the lines. What is larger than a letter, or lies mostly elsewhere, belongs to the drawing.
    """
    out = letters.copy()
    ink = (source < 128).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    covered = np.bincount(labels[letters & (ink > 0)], minlength=n)
    cut = (covered > 0.12 * stats[:, 4]) & (covered < stats[:, 4]) & (stats[:, 4] > 40)
    cut &= np.maximum(stats[:, 2], stats[:, 3]) < 1.8 * size
    cut[0] = False
    for k in np.flatnonzero(cut):
        m = max(5, round(0.25 * size))
        x, y, w, h = (int(c) for c in stats[k][:4])
        box = np.s_[max(0, y - m) : y + h + m, max(0, x - m) : x + w + m]
        shape = (labels[box] == k).astype("uint8")
        edges = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(shape, edges, -1, 1, cv2.FILLED)
        out[box] |= qa.grow(shape > 0, m)
    return out


def outlined(source, box):
    """Whether these words are white letters in a black outline, as teasers are. Paper around dialogue is open."""
    x, y, u, v = (max(0, round(k)) for k in box)
    m = round(0.3 * (v - y))
    part = (source[max(0, y - m) : v + m, max(0, x - m) : u + m] > 200).astype("uint8")
    n, labels = cv2.connectedComponents(part, connectivity=4)
    edge = np.zeros(n, bool)
    for side in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        edge[side] = True
    white = part > 0
    return white.any() and (white & ~edge[labels]).sum() > 0.35 * white.sum()


def end_matter(source, badge, rows, lines):
    """What a foreign edition prints over its last drawing: the badge with the title, the words beside it, teasers.

    Words where English has a line of its own belong to the story, and so do the lines above and below
    them. lines are the boxes of the English ones. Returns the area and its rows.
    """
    import transplant

    height = len(badge)
    at = np.nonzero(badge.any(axis=1))[0]
    top, bottom = int(at.min()), int(at.max())
    boxes = [(r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]) for r in rows]
    size = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    shared = lambda a, b: max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    teaser = {i for i, a in enumerate(boxes) if a[1] > 0.8 * height and (
        # Closing words are never part of the story, nor are the pieces of an effect across them.
        outlined(source, a) or rows[i].get("piece") or transplant.SRC_END.search(rows[i]["text"]))}
    told = {i for i, a in enumerate(boxes) if i not in teaser and any(
        shared(a, b) > 0.3 * min(size(a), size(b)) for b in lines)}
    fresh = set(told)
    while fresh:
        fresh = {i for i, a in enumerate(boxes) if i not in told | teaser and any(
            shared((a[0], a[1] - 0.6 * (a[3] - a[1]), a[2], a[3] + 0.6 * (a[3] - a[1])), boxes[k]) > 0
            and max(rows[i]["h"], rows[k]["h"]) < 1.4 * min(rows[i]["h"], rows[k]["h"]) for k in fresh)}
        told |= fresh
    hidden, marks = qa.grow(badge, 10), []
    for i, (x, y, u, v) in enumerate(boxes):
        beside = min(v, bottom) - max(y, top) > 0.5 * (v - y)
        if i not in told and (beside or i in teaser or y > 0.85 * height):
            marks.append(rows[i])
            m = max(10, round(0.35 * (v - y)))  # With the outline of the letters.
            lean = m + round(abs(rows[i].get("r", 0)) * (u - x) / 2)  # A slanted line reaches out of its box.
            hidden[max(0, round(y) - lean) : round(v) + lean, max(0, round(x) - m) : round(u) + m] = True
    return hidden, marks


def without_end_matter(image, hidden, english, shown):
    """image with the English drawing where hidden is set. What English hides as well is drawn anew."""
    return redraw(np.where(hidden & shown, english, image).astype("uint8"), hidden & ~shown)


def on_even_ground(page, source, rows, others=(), guide=None):
    """page without anything left of foreign closing words which stand on plain paper.

    There is no drawing under them, so no repair can be right but the paper itself. Black can be a plate of
    their own, which hides a drawing. others are boxes of English dialogue. A row they touch is no closing word.
    guide is the English scan, white where its closing strip lies. What it draws there is not wiped.
    """
    own = [r for r in rows if r["y"] > 0.85 * len(source) and not any(
        min(u, r["x"] + r["w"]) > max(x, r["x"]) and min(v, r["y"] + r["h"]) > max(y, r["y"]) for x, y, u, v in others)]
    words = lettering(source, own, np.ones(source.shape, bool))
    for r in own:  # Letters which touch the edge of their box belong to them as well.
        x, y, u, v = (max(0, round(k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        n, labels, stats, _ = cv2.connectedComponentsWithStats((source[y:v, x:u] < 128).astype("uint8"))
        words[y:v, x:u] |= np.isin(labels, [k for k in range(1, n) if stats[k][2] < 1.6 * r["h"] and stats[k][4] > 12])
    out, covered = page.copy(), qa.grow(words, 4)
    ys, xs = np.nonzero(covered)
    if not len(xs):
        return out
    # Joined letters can begin on paper and end on a drawing, so the ground is judged piece by piece.
    for top in range(int(ys.min()), int(ys.max()) + 1, 16):
        for left in range(int(xs.min()), int(xs.max()) + 1, 16):
            cell = np.s_[top : top + 16, left : left + 16]
            if not covered[cell].any():
                continue
            for reach in (22, 32, 44):  # In the middle of a large word the ground is further away.
                around = np.s_[max(0, top - reach) : top + 16 + reach, max(0, left - reach // 2 - 11) : left + 27 + reach // 2]
                ring = source[around][~covered[around]]
                if ring.size >= 150:
                    break
            else:
                continue
            ground = float(np.median(ring))
            if ground > 235 and (np.abs(ring - ground) < 30).mean() > 0.985 and (
                    guide is None or (guide[cell] < 170).mean() < 0.02):
                out[cell][covered[cell]] = round(ground)
    return out


def without_effect(page, source, near):
    """page with even paper or black where only the rest of a foreign effect stood."""
    out = page.copy()
    n, labels = cv2.connectedComponents(cut_effect(page, source, near).astype("uint8"))
    for k in range(1, n):
        here = labels == k
        ring = page[qa.grow(here, 8) & ~qa.grow(here, 2) & near]
        if not ring.size or (np.abs(ring - np.median(ring)) < 40).mean() <= 0.8:
            continue
        ground = float(np.median(ring))
        marks = np.abs(page - ground) > 40
        count, parts = cv2.connectedComponents((marks & here).astype("uint8"), connectivity=4)
        size = np.maximum(1, np.bincount(parts.ravel(), minlength=count))
        # What the repair drew there differs from the foreign page. Drawing goes on beyond the effect.
        new = np.bincount(parts[cv2.absdiff(page, source) > 40], minlength=count)
        beyond = np.bincount(parts[here & qa.grow(marks & ~here, 1)], minlength=count)
        rest = (new < 0.1 * size) & (beyond < 0.1 * size)
        rest[0] = False
        out[qa.grow(rest[parts], 2) & here & ~(marks & ~rest[parts])] = ground
    return out


def own_plate(source, rows):
    """Whether the source prints its closing words in white on a small black plate of its own."""
    import transplant

    for r in rows:
        if not transplant.SRC_END.search(r["text"]) or r["y"] < 0.85 * len(source):
            continue
        x, y, u, v = (max(0, round(k)) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        rings = []
        for near, far in ((0.1, 0.4), (2, 3)):
            a, b = round(near * r["h"]), round(far * r["h"])
            ring = np.zeros(source.shape, bool)
            ring[max(0, y - b) : v + b, max(0, x - b) : u + b] = True
            ring[max(0, y - a) : v + a, max(0, x - a) : u + a] = False
            rings.append(np.median(source[ring]))
        # Dark letters in a white keyline can stand on black art.
        n, _, stats, _ = cv2.connectedComponentsWithStats((source[y:v, x:u] < 128).astype("uint8"))
        letters = (stats[1:, 3] > 0.45 * r["h"]) & (stats[1:, 2] < 1.2 * r["h"])
        if rings[0] < 60 and rings[1] > 100 and letters.sum() < 3:
            return True
    return False


def open_plate(page, ref, source, rows, lines, seen=None):
    """Show the drawing under the English closing plate. Returns whether that was possible."""
    import transplant

    under = zone(page.shape, lines)
    if not under.any() or source is None or source.shape != page.shape or not os.path.exists(MODEL):
        return False
    if own_plate(source, rows):
        return False
    kept, plate = np.zeros(page.shape, bool), plate_lines(page.shape, lines)
    for i, (text, (x, y, u, v), _, h) in enumerate(lines):
        if i not in plate:
            m = round(0.3 * h)
            kept[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    under &= ~kept
    ends = np.zeros(page.shape, bool)
    for r in rows:
        if transplant.SRC_END.search(r["text"]):
            ends[max(0, round(r["y"])) : round(r["y"] + r["h"]), max(0, round(r["x"])) : round(r["x"] + r["w"])] = True
    letters = lettering(source, rows, under | ends) & ~kept
    # Beside the plate English shows what belongs there. The repair which agrees with it stays.
    soft = [cv2.GaussianBlur(i.astype("f"), (0, 0), 2) for i in (page, ref)]
    unknown = qa.grow(zone(page.shape, lines, 1.9, 0.9), 3)
    unknown |= strip_of(ref, lines)  # It can reach far beyond its words, and its black is no drawing.
    if seen is not None:
        unknown |= ~seen  # The English scan ends before the page does.
    wrong = qa.grow(np.abs(soft[0] - soft[1]) > 28, 5) | unknown
    fine = grainy(source, letters)
    wrong |= fine
    clean, rest = plain(source, letters)
    start = np.where(rest & ~wrong, page, clean).astype("uint8")
    # Plain ink or paper of the English page is known for certain.
    beside, nine = rest & ~unknown, np.ones((9, 9), "uint8")
    for tone, flat in ((0, cv2.dilate(ref, nine) < 12), (255, cv2.erode(ref, nine) > 246)):
        start[beside & flat] = tone
        wrong &= ~(beside & flat)
    drawn = redraw(start, rest & wrong)
    # A line which the model led elsewhere is taken from the English page itself.
    import page_audit

    soft = [cv2.GaussianBlur(i.astype("f"), (0, 0), 2) for i in (drawn, ref)]
    false = qa.grow(np.abs(soft[0] - soft[1]) > 32, 6) & beside & wrong & ~fine
    if false.any():
        clear = np.rint(page_audit.sharpened(ref, ref, ref < 0)).clip(0, 255)
        drawn[false] = clear[false]
        # What nobody shows has to go on from these lines.
        drawn = redraw(drawn, rest & unknown)
    page[under | letters] = drawn[under | letters]
    # An older fill can reach a little further than the letters. The print itself is whole there.
    print_ = cv2.GaussianBlur(source.astype("f"), (0, 0), 2)
    whole = qa.grow(letters, 40) & ~letters & ~kept & ~unknown & (np.abs(print_ - soft[1]) < 28)
    page[whole] = source[whole]
    return True


def net():
    if MODEL not in _NET:
        import torch

        _NET[MODEL] = torch, torch.jit.load(MODEL, map_location="cpu").eval()
    return _NET[MODEL]


def plain(source, letters):
    """Letters which stand on nothing but ink or paper need no drawing. Returns image and rest."""
    image, rest = source.copy(), letters.copy()
    n, labels = cv2.connectedComponents(letters.astype("uint8"))
    big = np.ones((25, 25), "uint8")
    for k in range(1, n):
        here = labels == k
        band = qa.grow(here, 10) & ~letters
        for tone, ground in ((0, source < 24), (255, source > 235)):
            # A balloon or a black shape close by is not the ground. A thin line can go on under them.
            other = cv2.morphologyEx((~ground & ~letters).astype("uint8"), cv2.MORPH_OPEN, big) > 0
            free = band & ~qa.grow(other, 4)
            # A single thin line which goes on under the letters is a drawing already.
            against = (source > 128) if tone == 0 else (source < 128)
            if free.sum() > 0.6 * band.sum() and ground[free].mean() > 0.99 and against[free].sum() < 12:
                image[here], rest[here] = tone, False
    return image, rest


def grainy(source, letters):
    """Where the print around the letters is grain or dense hatching.

    The English scan is too soft for it. A line of a sparse drawing it shows well.
    """
    free = (~letters).astype("f")
    fine = (np.abs(source.astype("f") - cv2.medianBlur(source, 5)) > 50) * free
    return cv2.blur(fine, (81, 81)) / np.maximum(cv2.blur(free, (81, 81)), 0.05) > 0.06


def redraw(image, hole, pad=160):
    """Fill the hole with strokes and tone carried on from around it."""
    ys, xs = np.nonzero(hole)
    if not len(ys):
        return image
    height, width = image.shape
    top, left = max(0, ys.min() - pad), max(0, xs.min() - pad)
    part = image[top : ys.max() + pad, left : xs.max() + pad]
    mask = hole[top : ys.max() + pad, left : xs.max() + pad]
    # The edge of the page is mirrored, so that lines run on towards it.
    down, right = 64 + -len(part) % 8, 64 + -part.shape[1] % 8
    down, right = down + -(len(part) + down) % 8, right + -(part.shape[1] + right) % 8
    a = np.pad(part, ((0, down), (0, right)), mode="reflect").astype("f") / 255
    b = np.pad(mask, ((0, down), (0, right)), mode="reflect").astype("f")
    torch, model = net()
    with torch.no_grad():
        got = model(torch.from_numpy(np.repeat(a[None, None], 3, 1)), torch.from_numpy(b[None, None]))
    got = as_hard(got[0].mean(0).numpy()[: len(part), : part.shape[1]] * 255, part, mask)
    out = image.copy()
    out[top : ys.max() + pad, left : xs.max() + pad][mask] = (
        np.where(got < 8, 0, np.where(got > 247, 255, got))[mask].round())  # Paper and ink are plain.
    return out


def as_hard(drawn, print_, hole):
    """What the model drew, with edges as hard as the print around it where that is solid ink on paper.

    The model leaves a grey smear between strokes. Dots of a screen and pale lines are grey themselves and stay so.
    """
    known = (~hole).astype("f")
    share = lambda ink: cv2.GaussianBlur(ink * known, (0, 0), 20)
    solid = share((print_ < 45).astype("f")) / np.maximum(share((print_ < 210).astype("f")), 1e-3)
    # Only a screen has pale dots all over. Hardened they would vanish. The soft edge of a stroke is pale as well.
    # In the middle of a wide gap only the print further away can tell.
    near = lambda what: sum(w * cv2.GaussianBlur((what & apart).astype("f") * known, (0, 0), s) for s, w in ((10, 1), (22, 0.2)))
    apart = ~qa.grow(print_ < 90, 2)
    pale = near((print_ > 140) & (print_ < 245)) / np.maximum(near(print_ > 140), 1e-3)
    amount = np.clip((solid - 0.45) / 0.2, 0, 1) * np.clip((0.3 - pale) / 0.12, 0, 1)
    hard = np.clip((cv2.GaussianBlur(drawn.astype("f"), (0, 0), 0.8) - 128) * 2.5 + 128, 0, 255)
    return drawn * (1 - amount) + hard * amount


def under_caption(source, rows, prints, end):
    """The drawing under the foreign closing words from another edition: (picture, area) or None.

    Every edition ends in words of its own at a place of its own. So a print is right where a second one
    agrees with it. end is the expression which finds the closing words among the rows read.
    """
    import other_editions

    marks = [r for r in rows if r["y"] > 0.82 * len(source) and end.search(r["text"])]
    if not marks or len(prints) < 2:
        return None
    area, around = np.zeros(source.shape, bool), np.zeros(source.shape, bool)
    for r in marks:
        for mask, m in ((area, max(14, round(0.75 * r["h"]))), (around, round(5 * r["h"]))):
            x, y, u, v = (round(k) for k in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
            mask[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    around &= ~qa.grow(area, 5)
    ready = []
    for image, valid in prints:
        valid = cv2.erode((np.asarray(valid) > 0).astype("uint8"), np.ones((5, 5), "uint8"), borderValue=1) > 0
        fitted = other_editions.matched(np.clip(image, 0, 255).astype("uint8"), source, around & valid)
        if fitted is not None and fitted[1] < 30:
            ready.append((fitted[1], fitted[0], valid, cv2.GaussianBlur(fitted[0].astype("f"), (0, 0), 3)))
    for error, image, valid, soft in sorted(ready, key=lambda r: r[0]):
        if valid[area].mean() < 0.9:
            continue
        for _, other, there, look in ready:
            both = area & valid & there
            if other is not image and both.sum() > 0.9 * area.sum() and np.percentile(np.abs(soft - look)[both], 99) < 40:
                return image, area & valid
    return None


def without_strip(page, source, box, prints, english=None):
    """Take the source edition's closing strip away. Returns the page, or None if that is not safe.

    The strip hides its drawing, so other editions have to show it. box is the strip's place
    (x, y, u, v). prints are the other editions laid onto the source, as pairs of an image and
    where it is valid. english is the English scan as such a pair, for what no print reaches.
    """
    import other_editions

    height, width = source.shape
    x, y, u, v = box
    tall = v - y
    # It runs on to the edge of the page, further than its words tell.
    x, u = 0 if x < tall else x, width if width - u < tall else u
    sl = np.s_[max(0, y - tall) : min(height, v + tall), max(0, x - tall) : min(width, u + tall)]
    top, left = sl[0].start, sl[1].start
    strip = np.zeros(source.shape, bool)
    strip[max(0, y) : v, max(0, x) : u] = True
    around = np.zeros(source.shape, bool)
    around[max(0, y - 6 * tall) : v + 6 * tall, max(0, x - 6 * tall) : u + 6 * tall] = True
    around &= ~qa.grow(strip, 15)
    ready = []
    for image, valid in prints:
        valid = cv2.erode(valid.astype("uint8"), np.ones((7, 7), "uint8"), borderValue=1) > 0
        fitted = other_editions.matched(image, source, around & valid)
        if fitted is not None and valid[strip].any():
            ready.append((fitted[0], valid, fitted[1], cv2.GaussianBlur(fitted[0].astype("f"), (0, 0), 3)))
    # Closing words of two editions never stand at the same place. So a print shows the drawing
    # where another one agrees with it, and a clean print finds such a witness everywhere.
    votes = [(r[1], r[3]) for r in ready]
    if english is not None:
        votes.append((english[1], cv2.GaussianBlur(english[0].astype("f"), (0, 0), 3)))
    inner = [cv2.erode(k.astype("uint8"), np.ones((9, 9), "uint8"), borderValue=1) > 0 for k, _ in votes]
    # The scans fit to a few pixels only, so a difference has to hold against such a shift.
    span = np.ones((9, 9), "uint8")
    range_ = [(cv2.erode(soft, span), cv2.dilate(soft, span)) for _, soft in votes]
    clean = []
    for i, r in enumerate(ready if len(votes) > 1 else ()):
        others = [k for k in range(len(votes)) if k != i]
        apart = np.min([np.where(inner[k], np.maximum(range_[k][0] - r[3], r[3] - range_[k][1]), 255) for k in others], axis=0)
        # Where no other print reaches nobody can tell. That may only be a small part.
        heard = strip & inner[i] & np.any([inner[k] for k in others], axis=0)
        if heard.sum() > 0.2 * strip.sum() and heard.sum() > 0.8 * (strip & inner[i]).sum() and (
                np.percentile(apart[heard], 99.5) < 45):
            clean.append(r)
    if not clean:
        return None
    clean.sort(key=lambda r: r[2])
    drawing, known = clean[0][:2]
    for image, valid, *_ in clean[1:]:
        drawing, known = np.where(known, drawing, image), known | valid
    if english is not None:
        drawing = np.where(known, drawing, english[0])
        known = known | english[1]
    # Everything which differs from the drawing and hangs together with the strip is the strip.
    soft = cv2.GaussianBlur(np.where(known, drawing, source).astype("f"), (0, 0), 3)
    gap = np.abs(cv2.GaussianBlur(source.astype("f"), (0, 0), 3) - soft)[sl] > 25
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(gap.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8")))
    size = np.bincount(labels[strip[sl]], minlength=n)
    touching = size > 0.02 * strip.sum()
    touching[0] = False
    gone = touching[labels]
    if not gone.any():
        return None
    ys, xs = np.nonzero(gone)
    # A strip which reaches the edge of this window would be cut in half.
    h, w = gone.shape
    if ys.min() < 3 and top > 0 or xs.min() < 3 and left > 0 or xs.max() > w - 4 and left + w < width:
        return None
    area = strip.copy()
    area[top + max(0, ys.min() - 6) : top + ys.max() + 7, left + max(0, xs.min() - 6) : left + xs.max() + 7] = True
    out = np.where(area & known, drawing, page)
    rest = area & ~known
    if rest.any():
        # At the very edge of the page there is not much to see. More than that is not made up.
        if rest.sum() > 0.25 * area.sum():
            return None
        out = redraw(out, rest)
    return out
