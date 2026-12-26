"""Set the lines which touch the drawing like the lines around them.

Where dark art runs into the letters, a line cannot be told apart from it, and no font fits
the two together. The other lines of its balloon already show the font, size, slant and
weight. Then only the place of each word is open, and every letter can be proven by itself.
"""

import cv2
import numpy as np

import block_type as bt
import visual_qa as qa

INK = 0.85  # How much of every letter must stand on printed ink.


def shape_of(engine, ref, item, row, pool):
    """How a neighbouring line which is already set was drawn: its parameters and its face."""
    face = pool.get((row.get("family"), row.get("face")))
    if face is None:
        return None
    x, y, u, v = item["box"]
    guide = ref[y:v, x:u]
    ink = bt.ink_box(guide, item["poly"], item["h"], any(c.islower() for c in item["readings"][0]))
    if ink is None:
        return None
    target = bt.lettering_only(guide, item["poly"])
    fit = bt.fit_line(*face, row.get("reading") or item["readings"][0], guide, ink, target,
                      bt.poly_slope(item["poly"]), span=bt.poly_span(item["poly"]))
    if not fit or fit[0] < 0.92:
        return None
    return fit[2], face


def places(word, p, dark, rows, columns):
    """Best origins for a word of known shape: ink under it, paper around it."""
    height, width = dark.shape
    cover = word.draw((*p[:2], *p[2:7]), dark.shape)
    ys, xs = np.nonzero(cover > 0.02)
    if not len(ys):
        return []
    t, b, l, r = max(0, ys.min() - 3), ys.max() + 4, max(0, xs.min() - 3), xs.max() + 4
    tile = cover[t:b, l:r]
    rim = qa.grow(tile > 0.3, 2) & ~qa.grow(tile > 0.3, 1)
    kernel = tile / max(1e-6, tile.sum()) - 0.6 * rim / max(1, rim.sum())
    pad = 60
    field = cv2.copyMakeBorder(dark.astype("f"), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    if field.shape[0] < kernel.shape[0] or field.shape[1] < kernel.shape[1]:
        return []
    score = cv2.matchTemplate(field, kernel.astype("f"), cv2.TM_CCORR)
    # Where the origin of the word would be for each cell of the map.
    oy, ox = np.arange(score.shape[0]) - pad - t + p[1], np.arange(score.shape[1]) - pad - l + p[0]
    score[(oy < rows[0]) | (oy > rows[1])] = -1
    score[:, (ox < columns[0]) | (ox > columns[1])] = -1
    found = []
    for _ in range(3):
        i, j = np.unravel_index(int(score.argmax()), score.shape)
        if score[i, j] <= 0:
            break
        found.append((float(score[i, j]), float(ox[j]), float(oy[i])))
        score[max(0, i - 4) : i + 5, max(0, j - 4) : j + 5] = -1
    return found


def without_art(dark, cover):
    """The print without dark art beyond the letters, which their outline cannot explain."""
    reach = qa.grow(cover > 0.3, 1)
    far = (dark > 0.35) & ~reach
    return np.where(qa.grow(far, 1) & ~reach, 0, dark)


def proof(word, p, shifts, guide, cover):
    """The weakest evidence for a single letter: (ink under it, paper around it, whole rim)."""
    near = guide[qa.grow(cover > 0.3, 3)]
    if not near.size:
        return 0, 0, 0
    black, white = np.percentile(near, 5), np.percentile(near, 90)
    if white - black < 110:
        return 0, 0, 0
    level = np.clip((white - guide.astype("f")) / (white - black), 0, 1)
    body = qa.grow(cover > 0.3, 1)
    ink, rims, all_rim = 1.0, 1.0, []
    for i, ch in enumerate(word.text):
        if not ch.isalnum():
            continue
        one = word.draw(p[:7], guide.shape, shifts, only=i)
        core = one > 0.7
        if core.any():
            ink = min(ink, float((level[core] > 0.5).mean()))
        rim = qa.grow(one > 0.3, 3) & ~qa.grow(one > 0.3, 1) & ~body
        if rim.any():
            light = level[rim] < 0.45
            rims = min(rims, float(light.mean()))
            all_rim.append(light)
    return ink, rims, float(np.concatenate(all_rim).mean()) if all_rim else 0


def left_over(guide, cover, height, dropped=""):
    """Whether ink as tall as a letter stands in the row which no letter explains.

    dropped names the end where the reading lost a letter, because art stands there.
    """
    ys, xs = np.nonzero(cover > 0.3)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    dark = (guide < 120) & ~qa.grow(cover > 0.3, 2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype("uint8"))
    thick = lambda mask: cv2.distanceTransform(np.pad(mask, 1).astype("uint8"), cv2.DIST_L2, 5).max()
    pen = thick(cover > 0.5)
    for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
        # Art comes from outside of the row, a letter stands in it. Black cloth between two words
        # stands there as well, but no pen draws so thick.
        if thick(labels[y : y + h, x : x + w] == k) > 1.3 * pen:
            continue
        if dropped == "end" and x >= right - 0.2 * height or dropped == "start" and x + w <= left + 0.2 * height:
            continue
        if (x + w > left and x < right and y >= top - 0.2 * height and y + h <= bottom + 0.2 * height
                and h > 0.55 * height and area > 0.08 * height * height):
            return True
    return False


def options(item):
    """The readings of a line, and those without a stroke of the drawing read as a letter."""
    words = bt.vocabulary()
    known = lambda t: all(w.lower().replace("'", "") in words or w.lower() in words
                          for w in bt.re.findall(r"[A-Za-z][A-Za-z']*", t))
    result = [r for r in item["readings"][:3] if known(r)]
    if result:
        return result
    for reading in item["readings"][:3]:
        for shorter in (reading[:-1].strip(), reading[1:].strip()):  # "I SEE" leaves a space in front.
            if len(shorter) >= 3 and known(shorter):
                result += [shorter, *([shorter + "."] if reading.startswith(shorter) else [])]
    return list(dict.fromkeys(result))


def fit(item, guide, reading, face, like):
    """Place the words of one line. Returns (score, words, cover) or None."""
    fonts, style = face
    wide, high, skew, weight, slope, sigma = like
    form = max(bt.forms(fonts, style, reading), key=len, default=None)
    if form is None:
        return None
    dark = 1 - guide.astype("f") / 255
    h = item["h"]
    begin, end = bt.poly_span(item["poly"])
    level = np.asarray(item["poly"])[:, 1]
    cap = -bt.Word(fonts, style, "E").top * high
    middle = (level.min() + level.max()) / 2 + cap / 2
    line = bt.Word(fonts, style, form)
    best = None
    for form in bt.forms(fonts, style, reading):
        line = bt.Word(fonts, style, form)
        base = (begin - wide * line.left, middle, wide, high, skew, weight, slope)
        found = places(line, base, dark, (middle - 0.45 * h, middle + 0.45 * h),
                       (begin - wide * line.left - 0.7 * h, end - wide * line.right + 0.7 * h))
        for score, x, y in found:
            if best is None or score > best[0]:
                best = score, line, (x, y)
    if best is None or best[0] < 0.25:
        return None
    _, line, (x, y) = best
    placed, position = [], 0
    for token in line.text.split(" "):
        if not token:
            position += 1
            continue
        word = bt.Word(fonts, style, token)
        run = wide * fonts.faces[style].getlength(line.text[:position])
        position += len(token) + 1
        start = (x + run, y + slope * run, wide, high, skew, weight, slope)
        near = places(word, start, dark, (start[1] - 0.12 * h, start[1] + 0.12 * h),
                      (start[0] - 0.3 * h, start[0] + 0.3 * h))
        q = np.array([*(near[0][1:] if near else start[:2]), wide, high, skew, weight, slope, sigma])
        room = np.array([0.1 * h, 0.08 * h, 0.05 * wide, 0.05 * high, 0.05, 0.15, 0.02, 0.4])
        shifts = None
        for _ in range(2):
            target = without_art(dark, word.draw(q[:7], dark.shape))
            better = bt.refine(word, target, q[:7], q[7], room)
            if better is None:
                return None
            q = better
        target = without_art(dark, word.draw(q[:7], dark.shape))
        rigid = word, q
        word, q, shifts = bt.fit_letters(word, q, target, cap)
        cover = word.draw(q[:7], dark.shape, shifts, scale=4)
        if proof(word, q, shifts, guide, cover)[0] < INK:
            # Print can join two letters or space them by hand.
            word, q, shifts = bt.fit_letters(*rigid, target, cap, elastic=True)
            cover = word.draw(q[:7], dark.shape, shifts, scale=4)
        placed.append((word, q, shifts, bt.agreement(cover, without_art(dark, cover), q[7]), cover))
    covers = [w[4] for w in placed]
    for a, b in zip(covers, covers[1:]):
        if ((a > 0.5) & (b > 0.5)).any():
            return None
    return min(w[3] for w in placed), placed, np.max(covers, axis=0)


def apply(engine, ref, image, lines, records, allowed, owned, disputed=()):
    """Set what is left of a balloon whose other lines are set. Returns how many lines."""
    done = [r for r in records if r.get("accepted") and r.get("family")]
    if not done:
        return 0
    faces = [(engine.fonts, i) for i in range(len(engine.fonts.faces))]
    faces += [(e.fonts, 0) for e, _ in engine.search.faces]
    pool = {}
    for f, i in faces:
        pool.setdefault((f.family, f.styles[i]), (f, i))

    def over(item, r):
        x, y, u, v = item["ink"]
        a, b, c, d = r["box"]
        return (min(u, c) - max(x, a) > 0.7 * min(u - x, c - a) and min(v, d) - max(y, b) > 0.6 * (v - y)
                and abs((b + d) - (y + v)) < item["h"])

    count = 0
    for group in bt.blocks([*lines, *disputed], lambda item: False):
        rows = [next((r for r in done if over(item, r)), None) for item in group]
        # What is set covers its ink. A record of a neighbouring line does not.
        def covered(item):
            x, y, u, v = item["box"]
            inner = np.zeros((v - y, u - x), "uint8")
            cv2.fillConvexPoly(inner, np.asarray(item["poly"], "int32"), 1)
            ink = (inner > 0) & (ref[y:v, x:u] < 90)
            return owned[y:v, x:u][ink].mean() if ink.any() else 1
        part = [covered(item) for item in group]
        # One word of a line can be missing, such as an I beside a fold of black cloth.
        left = [i for i, s in zip(group, part) if s < (0.93 if " " in i["readings"][0] else 0.3)]
        known = [(i, r) for i, r, s in zip(group, rows, part) if s > 0.3 and r is not None]
        if not left or not known:
            continue
        family = {r["family"] for _, r in known}
        if len(family) != 1:
            continue
        shapes = [s for i, r in known if (s := shape_of(engine, ref, i, r, pool))]
        if not shapes:
            continue
        numbers = np.array([[*p[2:]] for p, _ in shapes])
        like = np.median(numbers, axis=0)
        styles = list(dict.fromkeys((f, i) for _, (f, i) in shapes))
        for item in left:
            if not 0.7 < item["h"] / np.median([i["h"] for i, _ in known]) < 1.4:
                continue
            x, y, u, v = item["box"]
            m = round(0.6 * item["h"])
            box = max(0, x - m), max(0, y - m), min(ref.shape[1], u + m), min(ref.shape[0], v + m)
            sl = np.s_[box[1] : box[3], box[0] : box[2]]
            moved = dict(item, poly=np.asarray(item["poly"]) + (x - box[0], y - box[1]))
            guide, tried = ref[sl], []
            for reading in options(item):
                for face in styles:
                    if made := fit(moved, guide, reading, face, like):
                        there = [owned[sl][w[4] > 0.5].mean() if (w[4] > 0.5).any() else 1 for w in made[1]]
                        words = [w for w, k in zip(made[1], there) if k < 0.1]
                        if not words or any(0.1 <= k < 0.6 for k in there):
                            continue
                        whole = made[2]
                        made = min(w[3] for w in words), words, np.max([w[4] for w in words], axis=0), whole
                        checks = [proof(w[0], w[1], w[2], guide, made[2]) for w in made[1]]
                        tried.append((made[0], reading, face, made, [min(c) for c in zip(*checks)]))
            if not tried:
                continue
            tried.sort(key=lambda t: (-min(t[4][0], 0.95), -t[0]))
            score, reading, (fonts, style), (_, words, cover, whole), (ink, rim, around) = tried[0]
            cap = like[1] * -bt.Word(fonts, style, "E").top
            dropped = "" if reading in item["readings"] else (
                "end" if any(r[:-1] == reading.removesuffix(".") for r in item["readings"]) else "start")
            row = next((r for r in records if r["text"] == item["text"] and list(r["box"]) == list(item["box"])), None)
            new = row is None
            if new:
                row = dict(text=item["text"], box=list(item["box"]), accepted=False)
            row["neighbour_fit"] = [round(float(k), 3) for k in (score, ink, rim, around)]
            zone = qa.grow(cover > 0.3, 2) | (cover > 0.02)
            reason = ("shape" if score < 0.94 else "ink" if ink < INK else "rim" if rim < 0.25 or around < 0.6
                      else "more ink" if left_over(guide, whole, cap, dropped)
                      else "taken" if not allowed[sl][zone].all() or (owned[sl] & (cover > 0.3)).any() else None)
            if reason:
                row["reason"] = "neighbour " + reason
                continue
            trial = image[sl]
            free = zone & ~owned[sl]
            # The keyline is paper unless the drawing really crosses it.
            paper = free & ((guide > 120) | qa.grow(cover > 0.02, 1))
            value = np.rint(255 * (1 - cover)).astype("uint8")
            trial[paper] = value[paper]
            owned[sl] |= paper
            row.pop("reason", None)
            if new:  # A disputed reading, which has no record until it is settled.
                records.append(row)
            row.update(accepted=True, family=fonts.family, face=fonts.styles[style], score=round(float(score), 5),
                       metrics={}, reading=" ".join(w[0].text for w in words), glyphs=" ".join(w[0].text for w in words),
                       fitted_text="".join(c for w in words for c in w[0].text if c.isalpha()))
            row.setdefault("search", {})["decision"] = "neighbours"
            count += 1
    return count
