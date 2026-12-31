"""Judge a finished page without anyone looking at it.

The finished page must agree with the English page wherever we changed something, and must
read the same. Each finding names its kind, its box and how strong it is, so that only
these spots ever need a look.
"""

import difflib
import re

import cv2
import numpy as np

import closing
import page_audit
import visual_qa as qa

STRONG = 45
CUT = 100
TONE = 14


def spots(mask, strength, least, kind):
    if int(np.count_nonzero(mask)) < least:
        return []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(mask.astype("uint8"), np.ones((9, 9), "uint8")))
    found = []
    for k in range(1, n):
        x, y, w, h = map(int, stats[k][:4])
        own = (labels[y : y + h, x : x + w] == k) & mask[y : y + h, x : x + w]
        if own.sum() >= least:
            found.append(dict(kind=kind, box=[x, y, x + w, y + h], area=int(own.sum()),
                              strength=round(float(strength[y : y + h, x : x + w][own].mean()), 1)))
    return sorted(found, key=lambda f: -f["area"] * f["strength"])


def art(ours, ref, source, seen=None):
    """Places we changed which now disagree with the English page."""
    changed = cv2.dilate((cv2.absdiff(ours, source) > 40).astype("uint8"), np.ones((5, 5), "uint8")) > 0
    # Foreign lettering often stands on a white rim or plate. What lies around our change counts
    # too, even where the foreign page is just as blank.
    around = cv2.dilate(changed.astype("uint8"), np.ones((25, 25), "uint8")) > 0
    if seen is not None:
        changed, around = changed & seen, around & seen
    gap, was = page_audit.excess(ours, ref), page_audit.excess(source, ref)
    lost = changed & (gap < -STRONG) & (gap < was - 15) | around & (gap < -STRONG) & (ours > 245)
    extra = changed & (gap > STRONG) & (gap > was + 15)
    if not changed.any():
        return spots(lost, -gap, 40, "lost ink")
    # Restrict wide blurs (sigma=7 and detail sigma=9+2) to the 8-aligned padded bbox of changed pixels.
    ys, xs = np.nonzero(changed)
    H, W = ours.shape
    pad = 50
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    x0, x1 = max(0, (int(xs.min()) - pad) & ~7), min(W, int(xs.max()) + pad + 9)
    sl = np.s_[y0:y1, x0:x1]
    ch_sl = changed[sl]
    # Screentone is too faint for single strokes. Compare its mean over a wider area.
    mean = lambda a: cv2.GaussianBlur(a.astype("f"), (0, 0), 7)
    a, g, s = mean(ours[sl]), mean(ref[sl]), mean(source[sl])
    flat = cv2.erode(ref[sl], np.ones((15, 15), "uint8")) > 90
    pale_sl = ch_sl & flat & (a - g > TONE) & (a > 246) & (a - g > s - g + 8)
    # Print is always crisper than the soft English scan. Where it is not, it was smeared.
    own, full = detail(ours[sl]), detail(ref[sl])
    blurred_sl = ch_sl & (full > 18) & (own < 0.75 * full)
    if blurred_sl.any():
        blurred_sl &= (own < 0.75 * detail(source[sl])) | (source[sl] > 250)
    pale_spots = spots(pale_sl, a - g, 500, "wiped tone")
    blur_spots = spots(blurred_sl, full - own, 300, "smudged")
    for f in pale_spots + blur_spots:
        bx, by, bu, bv = f["box"]
        f["box"] = [bx + x0, by + y0, bu + x0, bv + y0]
    # What excess() forgives, because there is paper within 3 pixels: a cut in a line as thin as a panel border.
    cut = page_audit.excess(ref, ours)
    thin = changed & (cut > CUT) & (ours > 200) & ~lost
    return (spots(lost, -gap, 40, "lost ink") + spots(thin, cut, 40, "cut line") + spots(extra, gap, 60, "extra ink")
            + pale_spots + blur_spots)


def plate(ours, ref, source, box, height):
    """Something thick and bright which we put where English prints its closing plate on black.

    That plate is left out on purpose, so the page cannot be compared with English there.
    Foreign letters still standing there are found by reading.
    """
    here = page_audit.plate_on_black(ref, source, box, height)
    if here is None:
        return []
    new = ((ours > 60) & (source < 40)).astype("uint8")
    thick = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((5, 5), "uint8")) > 0
    return spots(thick & here & ~page_audit.beside_plate(ref, here), ours.astype("f"), 60, "left in plate")


def under_plate(ours, source, rows, lines):
    """Where English prints its closing plate, our page has to show the drawing of the source.

    rows are the lines read on the source page, lines those of the English page on ours.
    """
    here = closing.zone(ours.shape, lines)
    if not here.any() or closing.own_plate(source, rows):
        return []
    here &= ~qa.grow(closing.lettering(source, rows, here), 3)
    plate = closing.plate_lines(ours.shape, lines)
    for i, (_, (x, y, u, v), _, h) in enumerate(lines):
        if i not in plate:
            m = round(0.4 * h)
            here[max(0, y - m) : v + m, max(0, x - m) : u + m] = False
    here &= ~qa.grow(closing.cut_effect(ours, source, closing.zone(ours.shape, lines)), 3)
    gap = np.abs(ours.astype("f") - source)
    return spots((gap > 60) & here, gap, 40, "closing drawing")


def closing_rest(ours, source, lines):
    """Pieces of the English closing plate on a page which should have none.

    The other checks leave its place out, so nothing else would notice them. lines are (text, box, _, height).
    """
    import transplant

    here = np.zeros(ours.shape, bool)
    for text, (x, y, u, v), _, h in lines:
        if transplant.END_PLATE.search(text) and y > 0.85 * len(ours):
            m = round(2.2 * h)
            here[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    for text, (x, y, u, v), _, h in lines:
        if not transplant.END_PLATE.search(text):
            here[max(0, y - 9) : v + 9, max(0, x - 9) : u + 9] = False
    # White letters of a foreign effect which reached into this place gave way to what is behind them.
    here &= ~qa.grow(closing.cut_effect(ours, source, here), 3)
    new = here & (ours < 110) & (cv2.erode(source, np.ones((5, 5), "uint8")) > 200)
    return spots(new, 255 - ours.astype("f"), 60, "left in plate")


def words_left(ours, source, rows, english, guide=None):
    """What is left of foreign closing words on plain ground, where nothing at all should be seen.

    rows are those read on the foreign page, english the boxes of the English dialogue.
    """
    gap = cv2.absdiff(closing.on_even_ground(ours, source, rows, english, guide), ours)
    return spots(gap > 90, gap.astype("f"), 25, "foreign rest")


def erased_lines(ours, ref, source, seen):
    """Drawn strokes which both editions show and our page has lost."""
    inked = cv2.erode(ref, np.ones((3, 3), "uint8")) < 150
    gone = (source < 110) & inked & (ref < 190) & (cv2.erode(ours, np.ones((3, 3), "uint8")) > 190) & seen
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gone.astype("uint8"))
    long = (np.maximum(stats[:, 2], stats[:, 3]) >= 12) & (stats[:, 4] >= 20)
    long[0] = False
    return spots(long[labels], 255.0 - source, 20, "erased line")


def detail(a, sigma=9):
    a = a.astype("f")
    return np.sqrt(cv2.GaussianBlur((a - cv2.GaussianBlur(a, (0, 0), 2)) ** 2, (0, 0), sigma))


def lines(ours, ref, records, share=0.004):
    """Typeset lines which do not lie on the English print: a wrong, missing or displaced letter."""
    gap = np.abs(page_audit.excess(ours, ref))
    paper = cv2.blur(ref, (11, 11)) > 215
    found = []
    for r in records:
        if r.get("accepted"):
            x, y, u, v = (max(0, int(c)) for c in r["box"])
            rim = round(0.18 * (v - y))  # The box is wider than its letters. Art stands there.
            count = paper[y:v, x:u].copy()
            count[rim : v - y - rim, rim : u - x - rim] = True
            here = np.where(count, gap[y:v, x:u], 0)
            if here.size and (off := float((here > 32).mean())) > share:
                found.append(dict(kind="line differs", box=[x, y, u, v], text=r["text"], strength=round(off, 3)))
    return found


# The largest difference in one place of a line, in parts of its height squared. It is below .0034 in 966 good lines
# of three series and above .026 wherever one of 864 letters was taken out.
BROKEN = .006
NICK = 20  # A deviation of a letter in thousandths of its height squared. A lost thin letter has 25 and more.
PALE = 100  # Lighter than this is no letter.
DOUBTED = .0012  # Enough where the line also reads differently.


def kept_lines(english, records, known):
    """The English lines of real words which were not set in type, in the form of typeset ones."""
    done = [r["box"] for r in records if r.get("accepted")]
    result = []
    for text, (x, y, u, v) in english:
        real = [w for w in words(text) if len(w) > 1]
        inside = any(min(u, c) - max(x, a) > 0.6 * (u - x) and min(v, d) - max(y, b) > 0.5 * (v - y)
                     for a, b, c, d in done)
        if not inside and 14 <= v - y <= 90 and real and sum(w in known for w in real) >= 0.6 * len(real):
            result.append(dict(text=text, box=[x, y, u, v], accepted=True))
    return result


def apart(ours, ref):
    """How far both prints differ, asked from both sides.

    excess() allows for prints which lie 3 pixels apart. So next to white paper a thin stroke may be missing,
    unless it is also asked what of the English ink we show nowhere near.
    """
    return np.maximum(np.abs(page_audit.excess(ours, ref)), page_audit.excess(ref, ours))


def broken(ours, ref, records, read=(), english=(), source=None):
    """A missing or wrong letter in a typeset line. In a long line it is too small a share for lines().

    read and english are the lines read on both pages, as (text, box). source is the foreign page.
    """
    found = []

    def reads(rows, want, box):
        """Whether these words were read there, or None where nothing was. OCR reports some lines twice."""
        x, y, u, v = box
        here = [plain(t) for t, b in rows if min(u, b[2]) - max(x, b[0]) > .5 * min(u - x, b[2] - b[0])
                and y < (b[1] + b[3]) / 2 < v]
        return any(want in t for t in here) if here else None

    for r in records:
        x, y, u, v = (max(0, int(c)) for c in r["box"])
        middle = np.median(ours[y:v, x:u]) if ours[y:v, x:u].size else 128
        if not r.get("accepted") or not (middle < 20 if r.get("white") else middle > 235):
            continue  # On a drawing the drawing differs as well.
        sl = np.s_[max(0, y - 8) : v + 8, max(0, x - 8) : u + 8]
        gap = (apart(ours[sl], ref[sl]) > 60).astype("uint8")
        # The box is taller than its letters. The next line or a drawing can stand at its edges.
        rim = round(0.18 * (v - y))
        gap[: y - sl[0].start + rim] = 0
        gap[v - sl[0].start - rim :] = 0
        n, marks_, stats, _ = cv2.connectedComponentsWithStats(gap)
        stats[1:, 4][stats[1:, 2:4].min(1) < 2] = 0
        if source is not None:  # What the foreign page prints there as well is a drawing beside the letters.
            drawn = (source[sl] < 170) & (cv2.absdiff(ours[sl], source[sl]) < 60)
            drawn = cv2.dilate(drawn.astype("uint8"), np.ones((3, 3), "uint8"))
            stats[1:, 4][np.bincount(marks_.ravel(), drawn.ravel(), n)[1:] > 0.4 * stats[1:, 4]] = 0
        if not stats[1:, 4].any():
            continue
        a, b, w, h, area = (int(i) for i in stats[1 + stats[1:, 4].argmax()])
        off = area / (v - y) ** 2
        # Letters are black. A trace of grey is the drawing behind a caption, which only English shows there.
        spot = marks_ == 1 + stats[1:, 4].argmax()
        ink = float(np.percentile(np.minimum(ours[sl], ref[sl])[spot], 20))
        want = plain(r["text"])
        misread = bool(want) and reads(english, want, (x, y, u, v)) and reads(read, want, (x, y, u, v)) is False
        if off > BROKEN or off > DOUBTED and misread:
            left, top = sl[1].start + a, sl[0].start + b
            found.append(dict(kind="broken letter", box=[left, top, left + w, top + h], text=r["text"],
                              strength=round(min(99, 1000 * off), 1), misread=misread,
                              ink=round(ink)))
    return found


def marks(ours, ref, records):
    """Dots and other small marks of typeset lines which English shows and we do not."""
    found = []
    white = cv2.erode(ours, np.ones((5, 5), "uint8")) > 200
    for r in records:
        if not r.get("accepted") or r.get("white"):
            continue
        x, y, u, v = (max(0, int(c)) for c in r["box"])
        here = ref[y:v, x:u]
        height = v - y
        paper = here.size and np.median(here) > 235
        n, labels, stats, _ = cv2.connectedComponentsWithStats((here < 150).astype("uint8"))
        for k in range(1, n):
            a, b, w, h, area = stats[k]
            inside = a > 1 and b > 1 and a + w < u - x - 1 and b + h < height - 1
            if abs(b + h / 2 - height / 2) > 0.27 * height and not (paper and inside):
                continue  # Between two lines on black a gap of the rims looks like a mark.
            if area >= 14 and max(w, h) < 0.3 * height and white[y:v, x:u][labels == k].all() and here[labels == k].min() < 55:
                found.append(dict(kind="lost mark", box=[x + int(a), y + int(b), x + int(a + w), y + int(b + h)],
                                  text=r["text"], area=int(area), strength=int(255 - here[labels == k].min())))
    return found


def torn(ours, ref, source, seen=None, lines=()):
    """Small marks on paper, such as the dots of an ellipsis, which we show broken or not at all.

    lines are boxes of typeset text. Its dots are compared elsewhere.
    """
    ink = ours < 140
    changed = cv2.dilate((cv2.absdiff(ours, source) > 40).astype("uint8"), np.ones((9, 9), "uint8")) > 0
    n, labels, stats, middle = cv2.connectedComponentsWithStats((ref < 130).astype("uint8"))
    size = stats[:, 4]
    small = np.flatnonzero((size >= 12) & (size < 200) & (np.maximum(stats[:, 2], stats[:, 3]) < 20))
    found = []
    for k in small:
        x, y, w, h, area = (int(i) for i in stats[k])
        if area < 0.6 * w * h or max(w, h) > 1.6 * min(w, h) or x < 9 or y < 9:
            continue
        sl = np.s_[y - 7 : y + h + 7, x - 7 : x + w + 7]
        dot = labels[sl] == k
        around = qa.grow(dot, 6) & ~qa.grow(dot, 3)
        if (ref[sl][dot].min() > 50 or ref[sl][around].mean() < 215 or not changed[sl][dot].any()
                or seen is not None and not seen[sl][dot].all()):
            continue
        if (np.abs(middle[small] - middle[k]).max(1) < 45).sum() > 9:  # Dots of a screen have many neighbours.
            continue
        if any(a - 2 <= x and x + w <= c + 2 and b - 2 <= y and y + h <= d + 2 for a, b, c, d in lines):
            continue
        ys, xs = np.nonzero(dot)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        # The scan can lie a little beside the print.
        shown = max(float(ink[np.minimum(ys + a, len(ink) - 1), np.minimum(xs + b, ink.shape[1] - 1)].mean())
                    for a in range(-2, 3) for b in range(-2, 3))
        if shown < 0.75:
            found.append(dict(kind="torn mark", box=[x, y, x + w, y + h], area=area, strength=round(100 * (1 - shown), 1)))
    return found


def blocking(finding):
    """Faint disagreements and unknown words are only noted. Anything else holds the chapter."""
    return not (finding["kind"] in ("unknown word", "faint texture")
                or finding["kind"] == "line differs" and finding["strength"] < 0.015
                or finding["kind"] == "lost ink" and finding["strength"] < 50)


WITHHELD = "held hybrid"  # The first pass's reason for a page which it did not get right.
BAD_PAGE = 20  # From this score on a reader notices, so page_gate mends the page.
UNUSABLE = 50  # From here on the softer English page is the better one. Between sharp pages it stands out itself.
INK = ("lost ink", "cut line", "extra ink", "left in plate", "closing drawing", "worse than before", "smudged", "wiped tone",
       "flat grey", "foreign rest", "erased line", "wrong shade")


def damage(finding):
    """What one finding costs a page, from 0 to 100, by what a reader sees of it.

    A fault in the art counts by its size and contrast: a speck costs about 5 and a cut stroke of a
    large letter 20. Words weigh more, because a wrong one changes what the page says.
    """
    if not blocking(finding):
        return 0.0
    kind, strength = finding["kind"], float(finding["strength"])
    if kind in INK:
        cost = 1.3 * (finding.get("area", 0) * strength / 255) ** 0.5
    elif kind in ("missing text", "foreign text"):
        cost = max(30.0, 90 * strength)
    elif kind == "line differs":
        cost = 1000 * strength
    elif kind == "wrong font":
        cost = 60 * strength
    elif kind == "garbled art":
        cost = 0.6 * strength ** 0.5
    elif kind == "small print":
        cost = strength / 2
    elif kind == "broken letter" and not finding.get("misread") and strength < NICK and finding.get("ink", 0) > PALE:
        cost = 12.0  # The word reads as it should. A soft patch over the caption would be worse.
    elif strength > 99 and "duplicate" not in kind:  # Faded print, whose strength is its size.
        cost = 1.3 * (0.3 * strength) ** 0.5
    else:
        cost = {"wrong letter": 30, "broken letter": 30, "lost mark": 8, "torn mark": 3, "letter tip": 3,
                "not lettered": 30}.get(kind, 100)
    return min(100.0, cost)


def judgeable(page):
    """Whether the finished page can be judged, by its entry in the report of the first pass.

    A page the first pass withheld was lettered again since, so it is judged by what it looks like now.
    """
    return type(page.get("source")) is int and (page.get("reason") or WITHHELD) == WITHHELD


def score(findings):
    """How bad a page is: 0 without a visible fault, 100 where it cannot be used.

    Its worst fault counts most. Many faint ones do not add up to a page anybody would call bad.
    """
    return min(100, round(sum(damage(f) ** 2 for f in findings) ** 0.5))


def scores(findings):
    """The score of each page which has a fault."""
    pages = {}
    for f in findings:
        pages.setdefault(f["page"], []).append(f)
    return {page: n for page, own in sorted(pages.items()) if (n := score(own))}


def plain(text):
    return re.sub(r"[^a-z0-9\u0400-\u04ff\u0e00-\u0e7f]", "", text.lower())


def alike(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def confirmed(found, ours, ref, share=0.03):
    """Keep only text mismatches where the pixels disagree with the English page as well."""
    if not found:
        return []
    gap = apart(ours, ref) > STRONG
    kept = []
    for f in found:
        x, y, u, v = (max(0, c) for c in f["box"])
        # Another word altogether needs less proof than a line which reads a little differently.
        least = 0.3 * share if f["kind"] in ("missing text", "foreign text") and f["strength"] >= 0.8 else share
        if gap[y:v, x:u].size and gap[y:v, x:u].mean() > least:
            kept.append(f)
    return kept


def named(text, labels):
    """Whether this is one of the effects the first pass named. OCR reads them a little differently each time."""
    want = plain(text)
    labels = [plain(label) for label in labels]
    return any(label and (alike(want, label) >= 0.6 or len(label) > 2 and label in want) for label in labels)


def words(line):
    return [w.strip("'").lower() for w in re.findall(r"[A-Za-z']+", line.replace("\u2019", "'")) if w.strip("'")]


def text(read, english, known, reach=40):
    """Compare lines read on our page with the English ones. Both are (text, box) lists.

    Hand-drawn effects read differently every time, so a line only counts when it holds a
    real word: an English one that is gone, or one of ours that English does not have.
    """
    found = []

    def near(box, lines):
        x, y, u, v = box
        return [t for t, (a, b, c, d) in lines
                if min(u, c) - max(x, a) > -reach and min(v, d) - max(y, b) > -reach]

    for kind, here, there in (("missing text", english, read), ("foreign text", read, english)):
        for line, box in here:
            want = plain(line)
            real = [w for w in words(line) if len(w) >= 3 and w in known]
            if len(want) < 4 or kind == "missing text" and not real:
                continue
            others = [plain(t) for t in near(box, there)]
            pool = "".join(others)
            blocks = difflib.SequenceMatcher(None, want, pool, autojunk=False).get_matching_blocks()
            covered = sum(b.size for b in blocks if b.size >= 2) / len(want)
            best = max([alike(want, o) for o in others] + [covered])
            if best < 0.7:
                found.append(dict(kind=kind, box=[int(v) for v in box], text=line,
                                  strength=round(1 - best, 2)))
    return found


def spelling(records, known):
    """Typeset words nobody knows. A word cut by a hyphen is joined with the line below."""
    done, found = [r for r in records if r.get("accepted")], []
    line = lambda r: r.get("reading") or r["text"]

    def below(a, b):
        x, y, u, v = a["box"]
        c, d, e, f = b["box"]
        return min(u, e) - max(x, c) > 0.4 * min(u - x, e - c) and 0 < (d + f - y - v) / 2 < 1.1 * (v - y)

    for r in done:
        if r.get("second_reader") == "agreed":
            continue  # two independent readers saw this very word, so it is a name or a sound
        here = words(line(r))
        after = any(line(o).rstrip().endswith("-") and below(o, r) for o in done if o is not r)
        for i, w in enumerate(here):
            w = re.sub(r"'(s|ve|d|ll|re|m)$", "", w)
            if w in known or w.replace("'", "") in known or len(set(w)) < 3 or after and i == 0:
                continue
            if w.endswith("s") and w[:-1] in known:
                continue
            if i == len(here) - 1:  # OCR may miss the hyphen itself
                if any(w + (words(line(o)) or [""])[0] in known for o in done if o is not r and below(r, o)):
                    continue
            found.append(dict(kind="unknown word", box=[int(v) for v in r["box"]], text=f"{w} in {line(r)}", strength=1))
    return found
