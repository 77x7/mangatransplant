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
ALL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
LETTER = 0.93  # Each letter has to agree this well on its own. One wrong letter hardly changes the whole.
USUAL = "jscottcampbell"  # The publisher sets most names of effects in it.
TRIED = 8  # Faces fitted closely, after a glance at all.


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


def spellings(fonts, text, face=0):
    """The ways to write it. Labels use the I with bars inside a word, and OCR miscounts marks."""
    texts = [text]
    if marks := re.search(r"[!?]+$", text):
        core, run = text[: marks.start()], marks[0]
        texts += [core + run[0] * n for n in range(1, 4) if set(run) == {run[0]} and core + run[0] * n != text]
    # Nobody counts the letters of a scream, OCR neither.
    for run in re.finditer(r"([A-Z])\1{2,}", text):
        texts += [text[: run.start()] + run[1] * n + text[run.end() :] for n in (len(run[0]) - 1, len(run[0]) + 1)]
    out = []
    for t in texts:
        small = "".join(c if c == "I" else c.lower() for c in t)
        out += [t, small, *block_type.forms(fonts, face, t)]
        out += [block_type.INNER_I.sub(block_type.LONE_I, k) for k in (t, small)]
    return [t for t in dict.fromkeys(out) if set(t) <= fonts.chars[face] | {" ", block_type.LONE_I}]


def uprights(target, top, base, height):
    """The boxes of whatever stands as high as a letter on this line, as [(left, right)]."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((target > 0.4).astype("uint8"))
    x, y, w, h, _ = stats[1:].T
    tall = (h > 0.5 * height) & (h < 1.3 * height) & (y < (top + base) / 2) & (y + h > (top + base) / 2)
    return sorted(zip(x[tall].tolist(), (x + w)[tall].tolist()))


def ends(target, box, height):
    """Where the letters before closing dots may end. The drawing behind them often counts as more letters."""
    x0, top, x1, base = box
    edges = {right for left, right in uprights(target, top, base, height) if left >= x0 - 3 and x0 + 0.4 * (x1 - x0) < right < x1 - 3}
    return [(x0, top, right, base) for right in sorted(edges, reverse=True)[:4]]


def cut_short(words, target, height):
    """Whether a further letter of the print stands right behind the last one which was set."""
    word, q, shifts = words[-1][:3]
    last = max((i for i, c in enumerate(word.text) if c.isalpha()), default=None)
    if last is None:
        return False
    ys, xs = np.nonzero(word.draw(q[:7], target.shape, shifts, only=last) > 0.5)
    return len(xs) > 0 and any(xs.max() - 2 < left < xs.max() + 0.3 * height for left, _ in uprights(target, ys.min(), ys.max(), height))


def fitted(faces, text, guide, corners, height, outlined=False):
    """The best fit over all faces: (score, face, words, blur). guide shows black letters.

    outlined ones have but a thin line of paper around them.
    """
    target = block_type.lettering_only(guide, corners)
    (x0, y0), (x1, y1) = corners[0], corners[2]
    boxes = [(x0, y0 + 0.12 * height, x1, y1 - 0.12 * height)]
    if (box := block_type.ink_box(guide, corners, height)) is not None:
        boxes.insert(0, box)
    levels = [block_type._glance_level(b, target) for b in boxes]
    short = [tuple(float(v) for v in e) for b in boxes[:1] for e in ends(target, b, height)] if text.endswith("..") else []
    seen = [(max(block_type.glance(f, k, text, guide, b, target, prepared_level=lv) or 0
                 for b, lv in zip(boxes, levels)), i) for i, (f, k) in enumerate(faces)]
    options = {}
    # The glance is too coarse to rule out the usual font of the effects.
    seen = sorted(seen, reverse=True)
    for look, i in seen[:TRIED] + [s for s in seen[TRIED:] if plain(faces[s[1]][0].family) == USUAL]:
        if look < 0.5:
            continue
        for box in dict.fromkeys(tuple(float(v) for v in b) for b in boxes + short):
            found = block_type.fit_line(*faces[i], text, guide, box, target, span=(x0, x1),
                                        spellings=spellings(faces[i][0], text, faces[i][1]))
            if found and found[0] >= 0.75:
                key = i, found[1].marked, box in short
                if key not in options or found[0] > options[key][0]:
                    options[key] = *found, faces[i][0]
    best = None
    for option in sorted(options.values(), key=lambda o: -o[0])[:6 if short else 3]:
        made = finished(option, target, guide, height, outlined)
        if made and short and cut_short(made[2], target, height):
            continue
        if made and (best is None or made[0] > best[0]):
            best = made
        if best and best[0] > 0.975:
            break
    return best


def finished(option, target, guide, height, outlined):
    """One rough fit with every word and letter in its place: (score, face, words, blur) or None."""
    _, line, p, fonts = option
    words = block_type.fit_words(line, p, target, slack=1.5)
    if words and block_type.agreement(np.max([w[4] for w in words], axis=0), target, float(np.mean([w[1][7] for w in words]))) < 0.965:
        words = settled(words, target, 0.7 * height)
    if not words or not outlined and block_type.unprinted(words, guide):
        return None
    for word, q, shifts, *_ in words:
        if any(v < LETTER - 0.03 and not clean(word, i, q, shifts, target)
               for i, v in by_letter(word, q, shifts, target).items()):
            return None
    cover = np.max([w[4] for w in words], axis=0)
    blur = float(np.mean([w[1][7] for w in words]))
    return block_type.agreement(cover, target, blur), fonts, words, blur


def spread(word, q, shifts, target, height):
    """Give every letter its own place. A letterer spaces an effect by eye, a little wider or closer.

    Returns the shifts, the drawing and its agreement.
    """
    shifts, count = np.array(shifts, "f8"), len(word.parts)
    look = lambda s: word.draw(q[:7], target.shape, s)
    value = lambda s: block_type.agreement(look(s), target, q[7])
    best = value(shifts)
    for span, step, tail in ((0.3, 0.05, True), (0.1, 0.025, True), (0.06, 0.02, False)):
        moves = [d * height for d in np.arange(-span, span + 1e-6, step) if abs(d) > 1e-6]
        for i in range(count):
            for axis in (0, 1, 2) if not tail else (0,):
                trials = []
                for d in moves:
                    s = shifts.copy()
                    s[i : None if tail else i + 1, axis] += d if axis < 2 else 2 * d / height  # The last is its width.
                    trials.append((value(s), d, s))
                score, _, s = max(trials, key=lambda t: t[0])
                if score > best + 0.0005:
                    best, shifts = score, s
    return shifts, word.draw(q[:7], target.shape, shifts, scale=4), best


def shaped(word, q, shifts, target):
    """Size, slant and weight once more, now that the letters stand in their places."""
    q = np.array(q, "f8")
    value = lambda k: block_type.agreement(word.draw(k[:7], target.shape, shifts), target, k[7])
    best = value(q)
    for scale in (1.0, 0.5):
        for k, step in ((4, 0.04), (3, 0.03 * q[3]), (2, 0.03 * q[2]), (5, 0.3), (7, 0.15)):
            for d in (-2, -1, 1, 2):
                p = q.copy()
                p[k] += d * step * scale
                if k == 7 and p[k] < 0.5:
                    continue
                if (score := value(p)) > best + 0.0003:
                    best, q = score, p
    return q


def by_letter(word, q, shifts, target, only=None):
    """The agreement of every letter on its own, as {place in the word: agreement}, or that of only one."""
    whole = block_type.blurred(word.draw(q[:7], target.shape, shifts), q[7])
    result = {}
    for i, c in enumerate(word.text):
        if c.isalpha() and only in (None, i):
            near = cv2.dilate(word.draw(q[:7], target.shape, shifts, only=i), np.ones((5, 5), "uint8")) > 0.3
            result[i] = float(block_type.cosine(whole[near], target[near])) if near.any() else 0.0
    return result


def clean(word, i, q, shifts, target):
    """Whether this letter is printed as it is drawn. Strokes of the picture may touch it from outside."""
    cover = block_type.blurred(word.draw(q[:7], target.shape, shifts, only=i), q[7])
    near = cover > 0.05
    return near.any() and float(np.maximum(cover - target, 0)[near].sum() / cover[near].sum()) < 0.15


def misprint(word, i, q, shifts, target, zone):
    """What the drawing has wrong in this zone, in parts of the ink of the letter."""
    whole = block_type.blurred(word.draw(q[:7], target.shape, shifts), q[7])
    ink = word.draw(q[:7], target.shape, shifts, only=i).sum()
    return float(np.abs(whole - target)[zone].sum() / max(ink, 1))


def with_letter(word, i, form, q, shifts, height, target):
    """The word with another form of one letter in the same place: (agreement of the letter, word, shifts) or None."""
    if form == word.text[i] or form not in word.fonts.chars[word.face]:
        return None
    other = block_type.Word(word.fonts, word.face, word.marked[:i] + form + word.marked[i + 1 :])
    if len(other.parts) != len(word.parts):
        return None
    middle = lambda w: np.array([left + field.shape[1] / 2 for field, left, _ in w.parts])
    moved = np.array(shifts, "f8")
    moved[:, 0] += q[2] * (middle(word) - middle(other))
    best = None
    for axis, reach in ((0, np.arange(-0.24, 0.25, 0.04) * height), (1, np.arange(-0.16, 0.17, 0.04) * height),
                        (0, np.arange(-0.12, 0.13, 0.04) * height), (2, (0.08, -0.08)), (3, (0.08, -0.08))):
        start = moved if best is None else best[2]
        for d in reach:
            s = start.copy()
            s[i, axis] += d
            value = by_letter(other, q, s, target, i)[i]
            if best is None or value > best[0]:
                best = value, other, s
    return best


def settled(words, target, height):
    """Words whose letters nearly fit, with each letter in its place and in the form which was printed.

    Fonts by hand hold two forms of each letter, as capital and small one. OCR also takes one letter for another.
    """
    result = []
    for word, q, shifts, score, cover in words:
        shifts, cover, score = spread(word, q, shifts, target, height)
        if score < 0.975:
            q = shaped(word, q, shifts, target)
            shifts, cover, score = spread(word, q, shifts, target, height)
        each = by_letter(word, q, shifts, target)
        order = sorted(each, key=each.get)
        if len(each) > 2 and each[order[0]] < LETTER <= each[order[1]]:
            # Only a single wrong letter among good ones is a misreading. A stroke of the picture may touch
            # it, which no letter explains, so what counts is how much more the other one explains.
            i = order[0]
            zone = word.draw(q[:7], target.shape, shifts, only=i) > 0.3
            zone = cv2.dilate(zone.astype("uint8"), np.ones((2 * round(0.2 * height) + 1,) * 2, "uint8")) > 0
            options = [f for c in ALL if (f := with_letter(word, i, c, q, shifts, height, target))]
            wrong = lambda w, s: misprint(w, i, q, s, target, zone)
            if options:
                _, other, moved = min(options, key=lambda f: wrong(f[1], f[2]))
                moved, drawing, value = spread(other, q, moved, target, height)
                if wrong(other, moved) < wrong(word, shifts) - 0.12 and clean(other, i, q, moved, target):
                    word, shifts, cover, score = other, moved, drawing, value
        for i in order:
            now = by_letter(word, q, shifts, target, i)[i]
            found = with_letter(word, i, word.text[i].swapcase(), q, shifts, height, target) if now < 0.975 else None
            if found and found[0] > now + 0.01:
                moved, drawing, value = spread(found[1], q, found[2], target, height)
                if value > score + 0.002:
                    word, shifts, cover, score = found[1], moved, drawing, value
        result.append((word, q, shifts, score, cover))
    return result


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


def set_label(faces, text, ref, ground, corners, sure=SURE):
    """One label on this part of the page: (picture, what the type covers, facts) or (None, None, facts).

    facts["ink"] marks the letters themselves within what the type covers.

    ref is the scan of English, ground the page as sharp as it can be had. faces are pairs of a font file
    and the face in it.
    """
    facts = dict(score=0.0)
    best = None
    for letter in (0, 255):
        if best and best[0][0] > sure:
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
    # A lookalike gets this far with letters drawn by hand. Only the usual font is likely enough to be believed so soon.
    if score < (sure if plain(fonts.family) == USUAL else max(sure, 0.97)):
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
    # The fit compares shapes, and heavier letters under less blur look the same to it. But blur keeps the amount
    # of ink, so the scan tells how heavy they are.
    fitted_field, about = field, cv2.dilate((field > -0.5).astype("uint8"), np.ones((2 * round(2 * sigma) + 1,) * 2, "uint8")) > 0

    def surplus(grow):
        made = cv2.GaussianBlur(composed(ground, fitted_field + grow, max(0, rim - grow) if rim else 0, letter), (0, 0), sigma)
        return abs(float((made - want)[about].sum()))

    grow = min(np.arange(-1.6, 0.45, 0.1), key=surplus)
    field, rim = fitted_field + grow, max(0.0, rim - grow) if rim else 0
    made, off = gap(rim)
    # Around the letters old ones may look out, which stood a trace beside them. The scan tells where there is
    # paper, or solid black around white letters.
    beside = (field <= -rim) & (field > -max(rim, 0.09 * height) - 2)
    beside &= bare(want, (field < -rim - 4) & (field > -rim - 14), letter)
    made = np.where(beside, 255.0 - letter, made)
    # The keyline is part of the type, all else around it stays the drawing.
    zone = (field > -rim - 1) | beside
    facts.update(ink=field > -0.5, rim=round(float(rim), 1), grow=round(float(grow), 1), far=round(float(cv2.blur(off, (5, 5))[zone].max()), 1),
                 mean=round(float(off[zone].mean()), 1))
    if facts["far"] > (1.5 * FAR if score > 0.965 else 1.15 * FAR) or facts["mean"] > MEAN:
        return None, None, dict(facts, reason="stroke mismatch")
    return np.rint(made).clip(0, 255).astype("uint8"), zone, facts


def bare(scan, around, letter):
    """Where the scan has paper, or solid black round white letters, and not only a pale or a dark screen.

    A scan shows the dots of a screen as an even grey, so what counts is how far it lies from the tone around the label.
    """
    tone = float(np.median(scan[around])) if around.any() else 255.0 - letter
    if letter == 0:
        return scan > (max(170, (tone + 255) / 2) if tone < 240 else 170)
    return scan < (min(85, tone / 2) if tone > 15 else 85)


def plain(family):
    return re.sub(r"^cc|[^a-z0-9]", "", (family or "").lower())


def label_faces(engine):
    """The fonts of the labels of a series: its further voices, and the usual one of the publisher."""
    if not engine.search:
        return []
    names = {plain(f) for f in engine.search.dialogue} | {USUAL}
    names.discard(plain(engine.fonts.family))
    return [(e.fonts, 0) for e, _ in engine.search.faces if plain(e.fonts.family) in names]


def dialogue_faces(engine):
    """Every face the series is lettered in."""
    if not engine.search:
        return []
    names = {plain(f) for f in engine.search.dialogue} - {USUAL, plain(engine.fonts.family)}
    return [(engine.fonts, k) for k in range(len(engine.fonts.faces))] + [
        (e.fonts, 0) for e, _ in engine.search.faces if plain(e.fonts.family) in names]


def tried(labels, spoken):
    """The faces for an effect, each one once. Twice in the list, a few soft lookalikes push the right one out of the trials."""
    return labels + [(f, k) for f, k in spoken if not any(f is g and k == j for g, j in labels)]


def same_place(a, b):
    """Whether two boxes are one line which OCR reported twice."""
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    size = lambda k: (k[2] - k[0]) * (k[3] - k[1])
    return wide > 0 and high > 0 and wide * high > 0.75 * max(size(a), size(b))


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


def apply(engine, ref, page, sharp, lines, records, owned, seen, traced=None):
    """Set the labels among the lines which are not set yet. Returns the page and what the type covers.

    sharp is the enlarged scan or None. Records of the lines are changed to tell what was done.
    traced marks letters which are only the scan with harder edges. Type takes their place.
    """
    faces, spoken = label_faces(engine), dialogue_faces(engine)
    out, covered = page.copy(), np.zeros(page.shape, bool)
    if not faces:
        return out, covered
    if traced is not None:
        owned = owned & ~traced
    corners = {(text, *box): np.asarray(poly) + box[:2] for text, box, poly, _ in lines}
    for row in records:
        if not row.get("accepted") and any(o.get("accepted") and same_place(row["box"], o["box"]) for o in records):
            row["reason"] = "read twice"
    done = [r for r in records if r.get("accepted") and plain(r.get("family")) not in
            {plain(f.family) for f, _ in faces}]
    for row in records:
        text = block_type.clean_text(row["text"]).upper().strip()
        points = corners.get((row["text"], *row["box"]))
        if row.get("accepted") or row.get("reason") == "read twice" or points is None or not re.fullmatch(r"[.]*[A-Z][A-Z,.' -]*[A-Z][!?.,-]*", text):
            continue
        # A line of dialogue is in the font of its neighbours, and long enough to prove what it says.
        talk = in_a_balloon(row, done) or len(text.split()) > 3
        sure = SURE if not talk and row.get("reason") != "disputed reading" else 0.97
        height = min(cv2.minAreaRect(np.asarray(points, "f"))[1])
        if not 11 <= height <= 110:
            continue
        x, y, w, h = cv2.boundingRect(np.asarray(points, "int32"))
        m = round(0.8 * height) + 6
        place = np.s_[max(0, y - m) : y + h + m, max(0, x - m) : x + w + m]
        if not seen[place].all():
            continue
        # The page may show a soft copy of the label. The type goes onto the sharpest drawing there is.
        ground = out[place] if sharp is None else sharpened_copy(out[place], sharp[place], ref[place])
        made, zone, facts = set_label(
            spoken if talk else tried(faces, spoken), text, ref[place].astype("uint8"), ground, points - (place[1].start, place[0].start), sure)
        row["label"] = {k: v for k, v in facts.items() if k in ("score", "reason", "far", "mean", "rim", "grow")}
        if made is None:
            continue
        taken = (owned | covered)[place]
        # Lines above each other share their white edge, but never their strokes.
        if (facts["ink"] & taken & (np.abs(out[place].astype(int) - (0 if not facts["white"] else 255)) < 128)).sum() > 3:
            row["label"]["reason"] = "neighbor"
            continue
        zone = zone & ~taken | facts["ink"]
        out[place] = np.where(zone | (cv2.dilate(zone.astype("uint8"), np.ones((9, 9), "uint8")) > 0) & ~owned[place],
                              made, out[place])
        covered[place] |= zone
        row.pop("reason", None)
        row.update(accepted=True, family=facts["family"], face="Label", score=facts["score"], glyphs=facts["glyphs"],
                   white=facts["white"])
    return out, covered


def greys(image):
    return cv2.blur(((image > 45) & (image < 210)).astype("f"), (9, 9))


def relief(image):
    """How much the brightness varies around each pixel."""
    image = image.astype("f")
    return np.sqrt(np.maximum(cv2.blur(image * image, (9, 9)) - cv2.blur(image, (9, 9)) ** 2, 0)) + 4


def in_place(page, sharp, reach=3):
    """The enlarged scan with every letter moved to where the page has it.

    The lettering was pasted with local corrections, and a long line can be a pixel longer there than in the scan.
    Two copies which lie a pixel apart make ragged letters together.
    """
    height, width = page.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats((page < 128).astype("uint8"))
    x, y, w, h, size = stats.T
    inside = (x > reach) & (y > reach) & (x + w < width - reach) & (y + h < height - reach)
    letters = [i for i in range(1, n) if inside[i] and 10 <= h[i] <= 120 and w[i] <= 160 and size[i] >= 30]
    if not letters:
        return sharp
    here, there = (cv2.GaussianBlur(i.astype("f"), (0, 0), 1) for i in (page, sharp))
    moves = np.zeros((n, 2), "f")
    for i in letters:
        a, b, c, d = x[i] - 1, y[i] - 1, x[i] + w[i] + 1, y[i] + h[i] + 1
        field = there[max(0, b - reach) : d + reach, max(0, a - reach) : c + reach]
        want = here[b:d, a:c]
        score = cv2.matchTemplate(field, want, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(score)
        zero = a - max(0, a - reach), b - max(0, b - reach)
        if best < 0.9 or not (0 < u < score.shape[1] - 1 and 0 < v < score.shape[0] - 1):
            continue
        # The top of a parabola through the scores lies between the pixels.
        top = lambda p, q, r: 0.0 if p + r - 2 * q > -1e-6 else float(np.clip(0.5 * (p - r) / (p + r - 2 * q), -0.5, 0.5))
        move = (u - zero[0] + top(score[v, u - 1], best, score[v, u + 1]), v - zero[1] + top(score[v - 1, u], best, score[v + 1, u]))
        moves[i] = move if max(map(abs, move)) > 0.3 else 0
    if not moves.any():
        return sharp
    # What lies between two letters goes with the nearer one. Anything which is no letter stays.
    shapes = np.isin(labels, np.flatnonzero(size >= 30)[1:])
    _, nearest = cv2.distanceTransformWithLabels((~shapes).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    owner = np.zeros(nearest.max() + 1, "int32")
    owner[nearest[shapes]] = labels[shapes]
    move = moves[owner[nearest]]
    grid = np.mgrid[:height, :width].astype("f")
    return cv2.remap(sharp, grid[1] + move[..., 0], grid[0] + move[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sharpened_copy(page, sharp, ref):
    """The page with every soft copy of the scan in it replaced by the enlarged scan. Print stays.

    ref is the scan itself. Where it has a plain grey and the page has dots, they are those of another edition.
    """
    sharp = in_place(page, sharp)
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 2)
    copy = (np.abs(soft(page) - soft(sharp)) < 24) & (greys(page) > greys(sharp) + 0.06)
    screen = cv2.dilate((relief(ref) < 0.6 * relief(page)).astype("uint8"), np.ones((9, 9), "uint8")) > 0
    copy = cv2.morphologyEx(copy.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    copy = cv2.morphologyEx(copy, cv2.MORPH_OPEN, np.ones((5, 5), "uint8")) > 0
    return np.where(copy & ~screen & ~shaded(ref), sharp, page)


def shaded(ref):
    """Where the scan is grey for real, as in a glow or a dark drawing, and not only at the soft edge of a line.

    The enlarged scan has hard dots and stripes there, which stand out from the softer print around the lettering.
    """
    ref = np.clip(ref, 0, 255).astype("f")
    glow = cv2.dilate(slopes(ref).astype("uint8"), np.ones((9, 9), "uint8")) > 0
    return glow | (cv2.blur(((ref > 20) & (ref < 215)).astype("f"), (15, 15)) > 0.6)


def slopes(ref):
    """A glow is a slope without a line in it: hardly any pixel differs from the mean of those around it."""
    ref = np.clip(ref, 0, 255).astype("f")
    even = (ref > 40) & (ref < 215) & (np.abs(ref - cv2.GaussianBlur(ref, (0, 0), 2)) < 12)
    return cv2.erode(even.astype("uint8"), np.ones((3, 3), "uint8")) > 0


def gentle_edges(ref):
    """The strips where white fades to black less steeply than the scan blurs a hard edge, as in a narrow glow."""
    ref = np.clip(ref, 0, 255).astype("f")
    steep = np.hypot(cv2.Sobel(ref, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(ref, cv2.CV_32F, 0, 1, scale=1 / 8))
    near = lambda mask: cv2.dilate(mask.astype("uint8"), np.ones((15, 15), "uint8")) > 0
    edge = (ref > 70) & (ref < 185) & (steep > 14) & (steep < 60) & near(ref > 205) & near(ref < 45)
    edge = cv2.morphologyEx(edge.astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    # In a scan which is soft everywhere all lines look like that. A glow has the hard edges of its letters beside it.
    edge &= cv2.dilate((steep > 72).astype("uint8"), np.ones((61, 61), "uint8"))
    # Dots of a screen and the ends of strokes are gentle as well, but they form no strip.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(edge)
    strip = np.maximum(stats[:, 2], stats[:, 3]) >= 24
    strip[0] = False
    return strip[labels]


def with_glow_of(page, ref, strips=None):
    """The page with its gentle edges as smooth as in the scan. An enlarged scan has several hard ones there instead."""
    strips = gentle_edges(ref) if strips is None else strips
    if not strips.any():
        return page
    level = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 3)
    same = np.abs(level(page) - level(ref)) < 40  # Where the page has other art the scan says nothing.
    # A screen of dots beside the glow is print. The scan has only a flat grey for it.
    print_ = page.astype("f")
    dots = np.sqrt(np.maximum(0, cv2.blur(print_ ** 2, (7, 7)) - cv2.blur(print_, (7, 7)) ** 2)) > 12
    scan = np.clip(ref, 0, 255).astype("f")
    plain = np.sqrt(np.maximum(0, cv2.blur(scan ** 2, (7, 7)) - cv2.blur(scan, (7, 7)) ** 2)) < 12
    plain &= (level(ref) > 40) & (level(ref) < 225)
    same &= ~(cv2.dilate((dots & plain).astype("uint8"), np.ones((5, 5), "uint8")) > 0)
    near = cv2.dilate(strips.astype("uint8"), np.ones((13, 13), "uint8")) > 0
    share = cv2.GaussianBlur((near & same).astype("f"), (0, 0), 1.5)
    return np.rint(page * (1 - share) + ref * share).clip(0, 255).astype(page.dtype)


def sharper_lines(page, sharp, ref, lines, records, covered, seen):
    """The same around every line which could not be set, wherever it lies. Returns the page and their number."""
    out, count = page.copy(), 0
    done = {(r["text"], *r["box"]) for r in records if r.get("accepted")}
    known = {(r["text"], *r["box"]) for r in records}
    for text, box, poly, height in lines:
        if (text, *box) in done or not 11 <= height <= 160:
            continue
        pts = np.asarray(poly, "int32") + np.int32(box[:2])
        pad = round(0.35 * height)
        px0, py0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
        px1 = min(page.shape[1], int(pts[:, 0].max()) + pad + 1)
        py1 = min(page.shape[0], int(pts[:, 1].max()) + pad + 1)
        if px1 <= px0 or py1 <= py0:
            continue
        local = np.zeros((py1 - py0, px1 - px0), "uint8")
        cv2.fillConvexPoly(local, pts - np.int32([px0, py0]), 1)
        local = cv2.dilate(local, np.ones((2 * pad + 1,) * 2, "uint8")) > 0
        x, y, w, h = cv2.boundingRect(local.astype("uint8"))
        if not w or not h:
            continue
        zone_local = local[y : y + h, x : x + w]
        place = np.s_[py0 + y : py0 + y + h, px0 + x : px0 + x + w]
        # Very short lines have no record. In a drawing they are often no words at all.
        if (text, *box) not in known and (
                len(re.sub(r"\W", "", text)) < 2 or (ref[place][zone_local] > 215).mean() < 0.5):
            continue
        # A letter which the zone cuts has to be seen whole, or it is not put in its place.
        up, left, more = min(place[0].start, round(height)), min(place[1].start, round(height)), round(height)
        wide = np.s_[place[0].start - up : place[0].stop + more, place[1].start - left : place[1].stop + more]
        better = sharpened_copy(out[wide], sharp[wide], ref[wide])[up : up + h, left : left + w]
        use = zone_local & seen[place] & ~covered[place] & (better != out[place])
        if use.sum() > 30:
            out[place], count = np.where(use, better, out[place]), count + 1
    return out, count
