"""Set the small names of effects in type: tilted, with a keyline, black on white or white on black.

They are printed letters like any other, only laid over a drawing at some angle. Each one is turned
level, fitted like a line of dialogue and turned back. Its keyline is drawn as wide as English has it.
"""

import re

import cv2
import numpy as np

import block_type

CAP = 44  # Letters are fitted at least this high.
FINE = 4  # Pixels of the drawing for one of the page.
SURE = 0.955  # Agreement with the scan below which the font or the reading is wrong.
FAR, MEAN = 100, 30  # Largest and mean difference from the scan, once blurred like it.
TRIED = 6  # Faces fitted closely, after a glance at all.


def level(image, corners, border=255):
    """The label turned level: (picture, its corners there, letter height, matrix from the page)."""
    (cx, cy), (w, h), angle = cv2.minAreaRect(np.asarray(corners, "f"))
    if w < h:
        w, h, angle = h, w, angle - 90
    angle = (angle + 90) % 180 - 90
    times = max(1.0, CAP / h)
    size = int(times * (w + 2.4 * h)), int(times * 3 * h)
    move = cv2.getRotationMatrix2D((cx, cy), angle, times)
    move[:, 2] += (size[0] - 1) / 2 - cx, (size[1] - 1) / 2 - cy
    flat = cv2.warpAffine(image, move, size, flags=cv2.INTER_CUBIC, borderValue=border)
    x, y, a, b = (size[0] - 1) / 2, (size[1] - 1) / 2, times * w / 2, times * h / 2
    return flat, np.array([[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b]]), times * h, move


def spellings(fonts, text):
    """The ways to write it. Labels use the I with bars inside a word, and OCR miscounts marks."""
    texts = [text]
    if marks := re.search(r"[!?]+$", text):
        core, run = text[: marks.start()], marks[0]
        texts += [core + run[0] * n for n in range(1, 4) if set(run) == {run[0]} and core + run[0] * n != text]
    out = []
    for t in texts:
        small = "".join(c if c == "I" else c.lower() for c in t)
        out += [t, small, *block_type.forms(fonts, 0, t)]
        out += [block_type.INNER_I.sub(block_type.LONE_I, k) for k in (t, small)]
    return [t for t in dict.fromkeys(out) if set(t) <= fonts.chars[0] | {" ", block_type.LONE_I}]


def fitted(faces, text, guide, corners, height, outlined=False):
    """The best fit over all faces: (score, face, words, blur). guide shows black letters.

    outlined ones have but a thin line of paper around them.
    """
    target = block_type.lettering_only(guide, corners)
    (x0, y0), (x1, y1) = corners[0], corners[2]
    boxes = [(x0, y0 + 0.12 * height, x1, y1 - 0.12 * height)]
    if (box := block_type.ink_box(guide, corners, height)) is not None:
        boxes.insert(0, box)
    seen = [(max(block_type.glance(f, 0, text, guide, b, target) or 0 for b in boxes), i) for i, f in enumerate(faces)]
    best = None
    for look, i in sorted(seen, reverse=True)[:TRIED]:
        if look < 0.5:
            continue
        for box in boxes:
            found = block_type.fit_line(faces[i], 0, text, guide, box, target, span=(x0, x1),
                                        spellings=spellings(faces[i], text))
            if found and (best is None or found[0] > best[0]):
                best = *found, faces[i]
    if best is None or best[0] < 0.75:
        return None
    score, line, p, fonts = best
    words = block_type.fit_words(line, p, target, slack=1.5)
    if not words or not outlined and block_type.unprinted(words, guide):
        return None
    cover = np.max([w[4] for w in words], axis=0)
    blur = float(np.mean([w[1][7] for w in words]))
    return block_type.agreement(cover, target, blur), fonts, words, blur


def drawn(words, shape, move, size):
    """How far each pixel of the page lies inside the letters (positive) or outside, in pixels."""
    times = float(np.hypot(*move[0, :2]))
    fine = FINE / times
    big = tuple(int(np.ceil(k * fine)) for k in shape)
    cover = np.zeros(big, "f")
    for word, q, shifts, *_ in words:
        q, shifts = np.array(q[:7], "f8"), np.array(shifts, "f8")
        q[:2] = (q[:2] + 0.5) * fine - 0.5
        q[2:4] *= fine
        q[5] *= fine
        shifts[:, :2] *= fine
        np.maximum(cover, word.draw(q, big, shifts, scale=1), out=cover)
    ink = (cover > 0.5).astype("uint8")
    field = (cv2.distanceTransform(ink, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)) / FINE
    back = move * fine
    back[:, 2] += (fine - 1) / 2
    return cv2.warpAffine(field.astype("f"), back, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=-99)


def composed(ground, field, rim, letter):
    """Letters with a keyline of this width on the ground."""
    ink, line = np.clip(field + 0.5, 0, 1), np.clip(field + rim + 0.5, 0, 1)
    out = ground * (1 - line) + (255 - letter) * line if rim else ground.astype("f")
    return out * (1 - ink) + letter * ink


def set_label(faces, text, ref, ground, corners):
    """One label on this part of the page: (picture, what the type covers, facts) or (None, None, facts).

    ref is the scan of English, ground the page as sharp as it can be had.
    """
    facts = dict(score=0.0)
    best = None
    for letter in (0, 255):
        if best and best[0][0] > SURE:
            break
        guide, flat, height, move = level(ref if letter == 0 else 255 - ref, corners, 255)
        found = fitted(faces, text, guide, flat, height, letter == 255)
        if found and (best is None or found[0] > best[0][0]):
            best = found, letter, guide.shape, move
    if best is None:
        return None, None, dict(facts, reason="no fit")
    (score, fonts, words, blur), letter, shape, move = best
    facts = dict(score=round(float(score), 4), family=fonts.family, white=letter == 255,
                 glyphs=" ".join(w[0].text for w in words))
    if score < SURE:
        return None, None, dict(facts, reason="similarity")
    field = drawn(words, shape, move, ref.shape[::-1])
    height = min(cv2.minAreaRect(np.asarray(corners, "f"))[1])
    near = field > -0.35 * height
    sigma = max(0.8, blur / float(np.hypot(*move[0, :2])))
    want = ref.astype("f")

    def gap(rim):
        made = composed(ground, field, rim, letter)
        return made, np.abs(cv2.GaussianBlur(made, (0, 0), sigma) - want)

    widths = [0, *np.arange(1.0, max(2.0, 0.28 * height), 0.5)]
    rim = min(widths, key=lambda w: float(gap(w)[1][near].mean()))
    made, off = gap(rim)
    # Around the letters old ones may look out, which stood a trace beside them. The scan tells where there is
    # paper, or solid black around white letters.
    beside = (field <= -rim) & (field > -max(rim, 0.09 * height) - 2)
    beside &= (want > 170) if letter == 0 else (want < 85)
    made = np.where(beside, 255.0 - letter, made)
    # The keyline is part of the type, all else around it stays the drawing.
    zone = (field > -rim - 1) | beside
    facts.update(rim=float(rim), far=round(float(cv2.blur(off, (5, 5))[zone].max()), 1),
                 mean=round(float(off[zone].mean()), 1))
    if facts["far"] > (1.5 * FAR if score > 0.965 else 1.15 * FAR) or facts["mean"] > MEAN:
        return None, None, dict(facts, reason="stroke mismatch")
    return np.rint(made).clip(0, 255).astype("uint8"), zone, facts


def plain(family):
    return re.sub(r"^cc|[^a-z0-9]", "", (family or "").lower())


def label_faces(engine):
    """The fonts of the labels of a series: its further voices, and the usual one of the publisher."""
    if not engine.search:
        return []
    names = {plain(f) for f in engine.search.dialogue} | {"jscottcampbell"}
    names.discard(plain(engine.fonts.family))
    return [e.fonts for e, _ in engine.search.faces if plain(e.fonts.family) in names]


def in_a_balloon(row, others):
    """Whether it is one of several lines above each other, which are dialogue in one font."""
    x, y, u, v = row["box"]
    for o in others:
        a, b, c, d = o["box"]
        high, other = v - y, d - b
        if (o.get("accepted") and max(high, other) < 1.7 * min(high, other)
                and max(y, b) - min(v, d) < 0.4 * min(high, other)
                and abs(x + u - a - c) < 0.7 * max(u - x, c - a)
                and abs(y + v - b - d) > 0.5 * min(high, other)):
            return True
    return False


def apply(engine, ref, page, sharp, lines, records, owned, seen):
    """Set the labels among the lines which are not set yet. Returns the page and what the type covers.

    sharp is the enlarged scan or None. Records of the lines are changed to tell what was done.
    """
    faces = label_faces(engine)
    out, covered = page.copy(), np.zeros(page.shape, bool)
    if not faces:
        return out, covered
    corners = {(text, *box): np.asarray(poly) + box[:2] for text, box, poly, _ in lines}
    done = [r for r in records if r.get("accepted") and plain(r.get("family")) not in
            {plain(f.family) for f in faces}]
    for row in records:
        text = block_type.clean_text(row["text"]).upper().strip()
        points = corners.get((row["text"], *row["box"]))
        if (row.get("accepted") or points is None or not re.fullmatch(r"[A-Z][A-Z' -]*[A-Z][!?.,-]*", text)
                or len(text.split()) > 3 or in_a_balloon(row, done)):
            continue
        height = min(cv2.minAreaRect(np.asarray(points, "f"))[1])
        if not 11 <= height <= 110:
            continue
        x, y, w, h = cv2.boundingRect(np.asarray(points, "int32"))
        m = round(0.8 * height) + 6
        place = np.s_[max(0, y - m) : y + h + m, max(0, x - m) : x + w + m]
        if not seen[place].all():
            continue
        # The page may show a soft copy of the label. The type goes onto the sharpest drawing there is.
        ground = out[place] if sharp is None else sharpened_copy(out[place], sharp[place])
        made, zone, facts = set_label(faces, text, ref[place].astype("uint8"), ground, points - (place[1].start, place[0].start))
        row["label"] = {k: v for k, v in facts.items() if k != "family"}
        if made is None or (zone & (owned | covered)[place]).any():
            continue
        out[place] = np.where(zone | (cv2.dilate(zone.astype("uint8"), np.ones((9, 9), "uint8")) > 0) & ~owned[place],
                              made, out[place])
        covered[place] |= zone
        row.pop("reason", None)
        row.update(accepted=True, family=facts["family"], face="Label", score=facts["score"], glyphs=facts["glyphs"],
                   white=facts["white"])
    return out, covered


def greys(image):
    return cv2.blur(((image > 45) & (image < 210)).astype("f"), (9, 9))


def sharpened_copy(page, sharp):
    """The page with every soft copy of the scan in it replaced by the enlarged scan. Print stays."""
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 2)
    copy = (np.abs(soft(page) - soft(sharp)) < 24) & (greys(page) > greys(sharp) + 0.06)
    copy = cv2.morphologyEx(copy.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    copy = cv2.morphologyEx(copy, cv2.MORPH_OPEN, np.ones((5, 5), "uint8")) > 0
    return np.where(copy, sharp, page)


def sharper_lines(page, sharp, lines, records, covered, seen):
    """The same around every line which could not be set, wherever it lies. Returns the page and their number."""
    out, count = page.copy(), 0
    unset = {(r["text"], *r["box"]) for r in records if not r.get("accepted")}
    for text, box, poly, height in lines:
        if (text, *box) not in unset or not 11 <= height <= 160:
            continue
        zone = np.zeros(page.shape, "uint8")
        cv2.fillConvexPoly(zone, np.asarray(poly, "int32") + np.int32(box[:2]), 1)
        zone = cv2.dilate(zone, np.ones((2 * round(0.35 * height) + 1,) * 2, "uint8")) > 0
        x, y, w, h = cv2.boundingRect(zone.astype("uint8"))
        place = np.s_[y : y + h, x : x + w]
        better = sharpened_copy(out[place], sharp[place])
        use = zone[place] & seen[place] & ~covered[place] & (better != out[place])
        if use.sum() > 30:
            out[place], count = np.where(use, better, out[place]), count + 1
    return out, count
