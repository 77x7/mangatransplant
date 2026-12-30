"""Give the wide safety margin around sound effects back to dialogue and artwork.

The compositor protects far more than an effect, which can clip English letters and
keep scraps of the removed dialogue. Only the effect itself needs protection.
"""

import itertools
import re

import cv2
import numpy as np

import visual_qa as qa

# A word list also holds ag, ka and ut. Short reads must be words people use.
SHORT = set("""a i am an as at be by do go he if in is it me my no of oh on or so to up us we
all and any are but can did die for get had has her him his how its let man may men new not now off
old one our out own ran run saw say see she sir the too two use war was way who why won yes yet you""".split())


def ordinary(words):
    from block_type import vocabulary

    return all(w.lower() in (SHORT if len(w) <= 3 else vocabulary()) for w in words)


def printed_comma(guide, box, poly, height):
    """Whether the mark after a line is a comma. Its head stands on the baseline.

    A speck of the drawing below the last letter reads as one too.
    """
    x, y, u, v = box
    crop = guide[y:v, x:u]
    line = np.zeros_like(crop)
    cv2.fillConvexPoly(line, np.asarray(poly, "int32"), 1)
    n, labels, stats, centers = cv2.connectedComponentsWithStats((crop < 140).astype("uint8"))
    inside = np.bincount(labels[line > 0], minlength=n) > 0.3 * stats[:, 4]
    tall = [k for k in range(1, n) if inside[k] and stats[k, 3] > 0.35 * height]
    if not tall:
        return True
    last = max(tall, key=lambda k: stats[k, 0] + stats[k, 2])
    end, base = centers[last][0], stats[last, 1] + stats[last, 3]
    marks = [k for k in range(1, n) if k not in tall and centers[k][0] > end and stats[k, 4] >= 5
             and base - 0.5 * height < centers[k][1] < base + 0.4 * height]
    if base > np.median([stats[k, 1] + stats[k, 3] for k in tall]) + 0.1 * height:
        return True  # The last tall mark is the comma itself.
    speck = any(0 <= stats[k, 1] - base < 0.2 * height and max(stats[k, 2:4]) < 0.2 * height for k in marks)
    return not speck or any(stats[k, 1] < base for k in marks)


def printed_semicolon(guide, box, poly, height):
    """Whether a compact dot really stands above the comma at the end of a line.

    A stroke of the drawing which ends there reads as one, in every OCR engine.
    """
    x, y, u, v = box
    crop = guide[y:v, x:u]
    line = np.zeros_like(crop)
    cv2.fillConvexPoly(line, np.asarray(poly, "int32"), 1)
    n, labels, stats, centers = cv2.connectedComponentsWithStats((crop < 140).astype("uint8"))
    inside = np.bincount(labels[line > 0], minlength=n) > 0.3 * stats[:, 4]
    tall = [k for k in range(1, n) if inside[k] and stats[k, 3] > 0.55 * height]
    if not tall:
        return True
    end = max(stats[k, 0] + 0.6 * stats[k, 2] for k in tall)
    top, base = (np.median([stats[k, 1] + e * stats[k, 3] for k in tall]) for e in (0, 1))
    return any(
        3 <= stats[k, 4] and max(stats[k, 2:4]) < 0.34 * height and centers[k][0] > end
        and max(stats[k, 2:4]) < 2 * min(stats[k, 2:4]) + 1
        and top < centers[k][1] < 0.45 * top + 0.55 * base
        for k in range(1, n))


# OCR sometimes answers with Greek or Cyrillic letters which look the same in print.
LOOKALIKES = str.maketrans(
    "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧο" "АВЕКМНОРСТУХаеорсух",
    "ABEZHIKMNOPTYXo" "ABEKMHOPCTYXaeopcyx")


def without_outliers(lines):
    """Drop a reading much taller than the other readings of the same words at that place.

    Its box also holds something else, such as the outline of the balloon.
    """
    def same(a, b):
        (x, y, u, v), (c, d, e, f) = a[1], b[1]
        return (a[0] == b[0] and min(u, e) - max(x, c) > 0.7 * min(u - x, e - c)
                and min(v, f) - max(y, d) > 0.7 * min(v - y, f - d))

    kept = []
    for line in lines:
        others = [o[3] for o in lines if o is not line and same(line, o)]
        if len(others) >= 2 and line[3] > 1.4 * np.median(others):
            continue
        kept.append(line)
    return kept


def tidy_lines(lines, guide=None):
    """Remove marks which OCR adds to a line but no English letterer prints."""
    def level(poly):
        q = np.asarray(poly, "f")
        q = q[np.argsort(q[:, 0])]
        return abs(q[:2, 1].mean() - q[2:, 1].mean()) < 0.04 * np.ptp(q[:, 0])

    result = []
    for text, *rest in lines:
        text = text.translate(LOOKALIKES)
        if guide is not None and text.endswith(";") and not printed_semicolon(guide, *rest[:3]):
            text = text[:-1] + ","
        # Slanted lines have no common baseline to judge by.
        if guide is not None and text.endswith(",") and level(rest[1]) and not printed_comma(guide, *rest[:3]):
            text = text[:-1]
        clean = re.sub(r"[。、]+$", "", text)
        clean = re.sub(r"^[|_¦]\s*|\s*[|_¦]$", "", clean)
        clean = re.sub(r"\.{4,}", "...", clean).strip()
        clean = re.sub(r"(?<=[A-Z]{2}I)W\b(?!')", "N'", clean)  # No word ends like that, but ASKIN' does.
        # A drawn line above one of its dots makes a mark of it, RAAAAH..!. for RAAAAH...
        clean = re.sub(r"(?<=[A-Za-z])(?:\.{1,2}[!|:;']\.{1,2}|[!|:;']\.{2})$", "...", clean)
        result.append((clean or text, *rest))

    def cuts(line):
        # Columns where the upper or lower edge of the box runs through ink. A box which
        # is too low for the letters must not replace one which holds them.
        if guide is None:
            return 0
        x, y, u, v = line[1]
        dark = guide[:, x:u] < 110
        return sum(int((dark[k - 1] & dark[k]).sum()) for k in (y, v) if 0 < k < len(dark))

    def oversized(line):
        # The same words read twice, once with a box reaching over the next row.
        x, y, u, v = line[1]
        return any(o[0] == line[0] and line[3] > 1.5 * o[3] and x - 20 < o[1][0] < u
                   and y - 20 < o[1][1] < v and cuts(o) < 0.1 * (o[1][2] - o[1][0]) for o in result)

    def cut_short(line):
        # Read twice, once with a dot less. Its box ends too early, and the dots would be crowded into it.
        x, y, u, v = line[1]
        return line[0].endswith("..") and any(
            o is not line and o[0] == line[0] + "." and min(o[1][2], u) - max(o[1][0], x) > 0.7 * (u - x)
            and min(o[1][3], v) - max(o[1][1], y) > 0.7 * (v - y) for o in result)

    result = [line for line in without_outliers(result) if not oversized(line) and not cut_short(line)]
    result = opened_brackets(continued_words(result))
    if guide is not None:
        result = [full_height(guide, line, result) or line for line in result]
        result = [line for line in result if not drawn_letter(guide, line, result)]
        result = [leading_marks(guide, line) or line for line in result]
        result = [trailing_dots(guide, line) or line for line in result]
    return result


def opened_brackets(lines):
    """The lines with an opening bracket which was read as the C of a word there is none of, (TRAINED as CTRAINED.

    Its closing bracket has to follow on the line or below it, with nothing which opens it.
    """
    from block_type import vocabulary

    def closed(line):
        x, y, u, v = line[1]
        below = [o for o in lines if o is not line and min(o[1][2], u) - max(o[1][0], x) > 0.5 * min(o[1][2] - o[1][0], u - x)
                 and 0.5 * line[3] < o[1][1] - y < 9 * line[3]]
        for o in [line, *sorted(below, key=lambda o: o[1][1])]:
            if "(" in o[0]:
                return False
            if ")" in o[0]:
                return True
        return False

    result = []
    for line in lines:
        word = re.match(r"C([A-Z]{2,})(?![A-Za-z'’-])", line[0])
        known = vocabulary()
        if word and word[0].lower() not in known and word[1].lower() in known and closed(line):
            line = ("(" + line[0][1:], *line[1:])
        result.append(line)
    return result


def full_height(guide, line, lines):
    """The line with a box as tall as its letters, where OCR reported a much flatter one, or None.

    The rows above and below in the same balloon tell that the box is wrong, the ink how tall it is.
    """
    text, (x, y, u, v), poly, h = line
    count = sum(c.isalnum() for c in text)
    if count < 3 or not re.fullmatch(r"[A-Za-z0-9 ]+", text):
        return None
    q = np.asarray(poly) + (x, y)
    (left, top), (right, low) = q.min(0), q.max(0)
    rows = [o[3] for o in lines if o is not line and min(o[1][2], u) - max(o[1][0], x) > 0.5 * min(o[1][2] - o[1][0], u - x)
            and 0.5 * o[3] < abs((o[1][1] + o[1][3] - y - v) / 2) < 2.2 * o[3]]
    # Large lettering is an effect, and its strokes are no rows.
    if len(rows) < 2 or np.median(rows) > 60 or h > 0.78 * np.median(rows):
        return None
    size = float(np.median(rows))
    a, b = max(0, int(left - size)), max(0, int(top - size))
    crop = guide[b : int(low + size), a : int(right + size)]
    n, _, stats, centers = cv2.connectedComponentsWithStats((crop < 140).astype("uint8"))
    middle = (top + low) / 2 - b
    ids = [k for k in range(1, n) if 0.6 * size < stats[k, 3] < 1.25 * size and stats[k, 2] < 1.6 * size
           and left - a - 4 < centers[k][0] < right - a + 4 and abs(centers[k][1] - middle) < 0.45 * size]
    if len(ids) != count:
        return None
    x0, y0 = stats[ids, 0].min() + a - 2, stats[ids, 1].min() + b - 2
    x1, y1 = (stats[ids, 0] + stats[ids, 2]).max() + a + 2, (stats[ids, 1] + stats[ids, 3]).max() + b + 2
    m = round(0.4 * size)
    box = (max(0, int(x0 - m)), max(0, int(y0 - m)), min(guide.shape[1], int(x1 + m)), min(len(guide), int(y1 + m)))
    corners = np.array([[x0, y1], [x0, y0], [x1, y0], [x1, y1]]) - box[:2]
    return text, box, corners.astype("int32"), size


def drawn_letter(guide, line, lines):
    """Whether the first letter is part of the drawing beside the line.

    A tip of hair before HIS can read as THIS. Another reading of the same place must lack
    the letter, and all the others must stand free. A real letter can touch the drawing.
    """
    from block_type import vocabulary

    text, (x, y, u, v), poly, h = line
    word = re.match(r"[A-Za-z]{3,}", text)
    if not word or word[0][1:].lower() not in vocabulary():
        return False
    if not any(o[0] == text[1:] and x - h < o[1][0] < u and abs(o[1][1] - y) < 0.5 * h for o in lines):
        return False
    q = np.asarray(poly)
    zone = np.zeros((v - y, u - x), "uint8")
    cv2.fillConvexPoly(zone, q.astype("int32"), 1)
    a, b = min(x, round(h)), min(y, round(h))
    crop = guide[y - b : v + round(h), x - a : u + round(h)]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((crop < 140).astype("uint8"))
    zone = cv2.copyMakeBorder(zone, b, crop.shape[0] - b - zone.shape[0], a, crop.shape[1] - a - zone.shape[1],
                              cv2.BORDER_CONSTANT, value=0)
    inside = np.bincount(labels[zone > 0], minlength=n)
    free = [k for k in range(1, n) if inside[k] > 0.8 * stats[k, 4] and 0.45 * h < stats[k, 3] < 1.3 * h]
    if len(free) != sum(c.isalnum() or c in "!?&" for c in text) - 1:
        return False
    first, left = min(stats[k, 0] for k in free), q[:, 0].min() + a
    return bool(first - left > 0.3 * h)


def continued_words(lines):
    """Drop a stroke of art which OCR read as the first letter after a hyphenated line.

    PRESUM- and LABLY make no word, but PRESUM- and ABLY do.
    """
    from block_type import vocabulary

    known = vocabulary()
    result = []
    for line in lines:
        text, (x, y, u, v), poly, h = line
        word = re.match(r"[A-Za-z]{3,}", text)
        starts = []
        if word and word[0].lower() not in known:
            for other, (a, b, c, d), _, k in lines:
                head = re.search(r"([A-Za-z]{2,})-$", other.strip())
                if head and min(u, c) - max(x, a) > 0.4 * min(u - x, c - a) and 0.3 * h < (y + v - b - d) / 2 < 1.8 * h:
                    starts.append(head[1].lower())
        rest = word[0].lower() if word else ""
        # A crease before a line reads as one of the letters which are a single stroke.
        crease = not starts and text[0] in "JILl" and len(rest) >= 7 and rest not in known and rest[1:] in known
        if crease or starts and all(s + rest not in known and s + rest[1:] in known for s in starts):
            # The remaining letters begin about one letter further right.
            poly = np.asarray(poly).copy()
            left = poly[:, 0].min()
            poly[:, 0] = np.maximum(poly[:, 0], left + round((poly[:, 0].max() - left) / len(text)))
            line = text[1:], (x, y, u, v), poly, h
        result.append(line)
    return result


def trailing_dots(guide, line):
    """The line with an ellipsis which is printed after it but which OCR left out, or None."""
    text, (x, y, u, v), poly, h = line
    if not text[-1:].isalpha() or len(text) < 3 or not 12 <= h <= 60:
        return None
    q = np.asarray(poly, "f") + (x, y)
    q = q[np.argsort(q[:, 0])]
    end, base = q[2:, 0].max(), q[2:, 1].max()
    slope = (q[2:, 1].mean() - q[:2, 1].mean()) / max(1.0, q[2:, 0].mean() - q[:2, 0].mean())
    if abs(slope) > 0.1:
        return None
    a, b = max(0, int(end - 0.7 * h)), max(0, int(base - 0.7 * h))
    crop = guide[b : int(base + 0.3 * h), a : int(end + 1.8 * h)]
    n, _, stats, centers = cv2.connectedComponentsWithStats((crop < 140).astype("uint8"))
    dots = [k for k in range(1, n) if 0.07 * h < stats[k, 2] < 0.3 * h and 0.07 * h < stats[k, 3] < 0.3 * h
            and stats[k, 0] > 0 and stats[k, 0] + stats[k, 2] < crop.shape[1]]
    dots.sort(key=lambda k: centers[k][0])
    # Specks of the drawing can stand between the dots.
    for run in map(list, itertools.combinations(dots[:16], 3)):
        c, size = centers[run], stats[run][:, 2:4]
        steps = np.diff(c[:, 0])
        if (steps.max() < 1.25 * steps.min() and 0.12 * h < steps.min() and steps.max() < 0.55 * h
                and np.ptp(c[:, 1] - slope * c[:, 0]) < 0.08 * h and size.max() <= 1.5 * size.min()
                and c[0, 0] + a - end < 0.6 * h
                # Nothing else of the line may follow.
                and not any(k not in run and stats[k, 3] > 0.4 * h and c[0, 0] < centers[k][0] < c[2, 0]
                            and stats[k, 1] + stats[k, 3] > c[:, 1].min() for k in range(1, n))):
            right = int(a + c[2, 0] + size[2, 0] / 2 + 3)
            if right <= end:
                return None
            p = q.copy()
            p[2:, 1] += slope * (right - p[2:, 0])
            p[2:, 0] = right
            low = p[2:][np.argsort(p[2:, 1])]
            near = p[:2][np.argsort(p[:2, 1])]
            ring = np.array([near[0], low[0], low[1], near[1]]) - (x, y)
            u = min(guide.shape[1], max(u, right + round(0.2 * h)))
            return text + "...", (x, y, u, v), np.rint(ring).astype("int32"), h
    return None


def leading_marks(guide, line):
    """An opening quote or dots printed before a line which OCR left out, or None.

    Without them in the line, later art repairs erase the marks as specks.
    """
    text, (x, y, u, v), poly, h = line
    if not text[:1].isalpha() or not text.upper() == text or not 12 <= h <= 60:
        return None
    q = np.asarray(poly, "f") + (x, y)
    q = q[np.argsort(q[:, 0])]
    left, top, base = q[:2, 0].min(), q[:2, 1].min(), q[:2, 1].max()
    if q[2:, 0].max() - left < 1.5 * h or abs(
            q[:2, 1].mean() - q[2:, 1].mean()) > min(0.5 * h, 0.12 * (q[2:, 0].max() - left)):
        return None
    a, b = max(0, int(left - 2.4 * h)), max(0, int(top - 0.3 * h))
    crop = guide[b : max(0, int(base + 0.4 * h)), a : max(0, int(left + 0.6 * h))]
    if not crop.size:
        return None  # The word lies past the edge of the page.
    n, labels, stats, centers = cv2.connectedComponentsWithStats((crop < 140).astype("uint8"))
    # The first letter gives the exact height and start of the row.
    letters = [k for k in range(1, n) if stats[k, 3] > 0.5 * h and stats[k, 0] + a > left - 0.4 * h
               and centers[k][1] + b > top and stats[k, 3] < 1.2 * h]
    if not letters:
        return None
    first = min(letters, key=lambda k: stats[k, 0])
    lx, ly, _, lh = stats[first][:4]
    marks = []
    for k in range(1, n):
        mx, my, mw, mh, area = stats[k]
        if k == first or area < 5 or mx + mw > lx + 2 or max(mw, mh) > 0.8 * lh or mx == 0:
            continue
        own = labels == k
        ring = qa.grow(own, 3) & ~qa.grow(own, 1) & (labels == 0)
        if not ring.any() or (crop[ring] > 185).mean() < 0.7:
            continue
        low, high = my + mh > ly + 0.75 * lh, my + mh < ly + 0.62 * lh
        # Neighbouring dots can run together in a soft scan.
        if low and mh < 0.36 * lh and mw < 0.8 * lh and abs(my + mh - ly - lh) < 0.25 * lh:
            marks.append((mx, "dot", k))
        elif high and max(mw, mh) < 0.5 * lh and mh > 0.16 * lh and my > ly - 0.35 * lh:
            marks.append((mx, "quote", k))
    dots = sorted((m for m in marks if m[1] == "dot"), reverse=True)
    quotes = [m for m in marks if m[1] == "quote"]
    run, edge = [], lx
    for m in dots:
        if edge - m[0] < 0.75 * lh:
            run.append(m)
            edge = m[0]
    count = sum(1 + (stats[k, 2] > 1.5 * stats[k, 3]) for *_, k in run)
    tall = [stats[k, 3] for *_, k in run]
    # Speed lines and handwriting also leave short marks here. An ellipsis has at
    # least two separate parts of one height.
    alike = len(run) >= 2 and max(tall) <= 1.5 * min(tall) and max(stats[k, 2] for *_, k in run) < 0.6 * lh
    run = run if count == 3 and alike else []
    edge = run[-1][0] if run else lx
    quotes = [m for m in quotes if -0.75 * lh < m[0] - edge < 0.3 * lh and m[0] < lx - 2]
    if not run:
        # Grass and hair look like a quotation mark too often to guess without dots.
        return None
    prefix = ('"' if len(quotes) in (1, 2) else "") + "..."
    used = [m[2] for m in run] + ([m[2] for m in quotes] if prefix[0] == '"' else [])
    start = a + min(stats[k, 0] for k in used) - 4
    rise = b + min(stats[k, 1] for k in used) - 3
    nx, ny = max(0, int(start - 0.4 * h)), max(0, min(y, int(rise - 0.2 * h)))
    p = q.copy()
    p[0, 0] = p[1, 0] = start
    top_left = 0 if p[0, 1] < p[1, 1] else 1
    p[top_left, 1] = min(p[top_left, 1], rise)
    right = p[2:][np.argsort(p[2:, 1])]
    ends = p[:2][np.argsort(p[:2, 1])]
    ring = np.array([ends[0], right[0], right[1], ends[1]]) - (nx, ny)
    return prefix + text, (min(x, nx), ny, u, v), np.rint(ring - (min(x, nx) - nx, 0)).astype("int32"), h


def drawn_letters(guide, lines, prints):
    """Split off single letters which are really part of the drawing.

    OCR reads creases and scratches as a W or a V. Lettering changes from one edition
    to the next, but a drawing is the same in all of them. Returns the remaining lines
    and the area of the drawn marks. prints is only called when it is needed.
    """
    mask = np.zeros(guide.shape, bool)
    lone = [line for line in lines if re.fullmatch(r"[A-Za-z]", line[0].strip())]
    if not lone:
        return lines, mask
    drawn = []
    for line in lone:
        _, (x, y, u, v), poly, h = line
        sl = np.s_[max(0, y) : v, max(0, x) : u]
        area = np.zeros(guide[sl].shape, "uint8")
        cv2.fillConvexPoly(area, np.asarray(poly, "int32") + (x - max(0, x), y - max(0, y)), 1)
        page = cv2.GaussianBlur(guide[sl].astype("f"), (0, 0), 1.5)[area > 0]
        if page.size < 60 or page.std() < 8:
            continue
        same = 0
        for print_, _, valid in prints():
            if valid[sl][area > 0].all():
                other = cv2.GaussianBlur(print_[sl].astype("f"), (0, 0), 1.9)[area > 0]
                same += other.std() > 5 and np.corrcoef(page, other)[0, 1] > 0.75
        if same >= 2:
            drawn.append(line)
            mask[sl] |= qa.grow(area > 0, 3)
    return [line for line in lines if not any(line is d for d in drawn)], mask


def label_box(label, shape, margin):
    cx, cy, w, h = label[:4]
    x, y = max(0, round(cx - w / 2 - margin)), max(0, round(cy - h / 2 - margin))
    return np.s_[y : min(shape[0], round(cy + h / 2 + margin)),
                 x : min(shape[1], round(cx + w / 2 + margin))]


def printed_effects(core, effects):
    """The effects alone, without any margin."""
    mask = core.copy()
    for *_, sl, inside in effects:
        mask[sl] |= inside
    return mask


def fixed_effects(shape, core, effects, suppressed, redraws=()):
    """Pixels which must stay exactly as the source printed them."""
    hard = qa.grow(core, 5)
    for *_, sl, inside in effects:
        y, x = max(0, sl[0].start - 6), max(0, sl[1].start - 6)
        pad = np.zeros((inside.shape[0] + 12, inside.shape[1] + 12), bool)
        pad[6:-6, 6:-6] = inside
        pad = qa.grow(pad, 5)[y - sl[0].start + 6 :, x - sl[1].start + 6 :]
        view = hard[y : y + pad.shape[0], x : x + pad.shape[1]]
        view |= pad[: view.shape[0], : view.shape[1]]
    for label in suppressed:
        hard[label_box(label, shape, 6)] = True
    for r in redraws:
        if r.get("box"):
            x, y, u, v = r["box"]
            hard[y:v, x:u] = True
    return hard


def end_plate(shape, words):
    """The strip of a closing plate. A later stage replaces it as a whole."""
    mask = np.zeros(shape, bool)
    for w in words:
        if re.match(r"\s*continua[.!…\s]*$", w["text"], re.I) and w["y"] > 0.8 * shape[0]:
            mask[max(0, round(w["y"] - 1.6 * w["h"])) :] = True
    return mask


def repeated_labels(lines, suppressed):
    """Further copies of a sound label which was left out elsewhere on the page.

    Strokes beside a tilted copy spoil its reading, so it is missed and can stay
    in part. One removal is no pattern, two at different places are.
    """
    places = {}
    for cx, cy, w, h, *name in suppressed:
        token = re.sub(r"[^A-Z]", "", str(name[0]).upper()) if name else ""
        spots = places.setdefault(token, [])
        if len(token) >= 3 and all(np.hypot(cx - a, cy - b) > max(w, h) for a, b in spots):
            spots.append((cx, cy))
    names = {t for t, spots in places.items() if len(spots) >= 2}
    found = []
    for text, (x, y, u, v), *_ in lines:
        token = re.sub(r"[^A-Z]", "", text.upper())
        name = next((t for t in names if t in token and len(token) <= len(t) + 2), None)
        if name and " " not in text.strip():
            found.append(((x + u) / 2, (y + v) / 2, 0.8 * (u - x), 0.8 * (v - y), name))
    return found


def spoken(lines, suppressed):
    """Lines of dialogue, without English sound labels which were left out."""
    result = []
    for line in lines:
        x, y, u, v = line[1]
        cx, cy = (x + u) / 2, (y + v) / 2
        token = re.sub(r"[^A-Z]", "", line[0].upper())

        def same(label):
            a, b, w, h, *name = label
            if abs(cx - a) < 0.5 * w + 12 and abs(cy - b) < 0.5 * h + 12:
                return True
            # OCR reads strokes beside a tilted label as further letters.
            name = re.sub(r"[^A-Z]", "", str(name[0]).upper()) if name else ""
            return (len(name) >= 3 and name in token and len(token) <= len(name) + 2
                    and np.hypot(cx - a, cy - b) < 0.75 * max(w, h))

        if not any(same(label) for label in suppressed):
            result.append(line)
    return result


def clipped(guide, image, lines, allowed):
    """Lettering of dialogue lines which lost only a part to a safety margin."""
    from print_mosaic import lettering_zone

    result = np.zeros_like(allowed)
    for line in lines:
        x, y, u, v = line[1]
        if sum(c.isalpha() for c in line[0]) < 3 or allowed[max(0, y) : v, max(0, x) : u].all():
            continue
        zone = lettering_zone(guide, [line])
        if not zone.any() or allowed[zone].mean() < 0.6:
            continue
        # Some of its ink must really be missing.
        ink = zone & ~allowed & (guide < 90)
        nearly = allowed[zone].mean() > 0.95
        if nearly or ink.sum() >= 8 and (image[ink] > 150).mean() > 0.15:
            result |= zone
    return result


def variation(a, size=21):
    mean = cv2.blur(a, (size, size))
    return np.sqrt(np.maximum(0, cv2.blur(a * a, (size, size)) - mean * mean))


def extra_marks(image, guide, area):
    """Small separate marks of source ink where English shows no ink at all."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((image < 128).astype("uint8"))
    bare = cv2.erode(guide, np.ones((5, 5), "uint8"), borderType=cv2.BORDER_REPLICATE) > 160
    inside = np.bincount(labels[area], minlength=n)
    alone = np.bincount(labels[area & bare], minlength=n)
    size = np.maximum(stats[:, 2], stats[:, 3])
    # Halftone dots and grain are smaller, and English shows their tone.
    small = (stats[:, 4] >= 12) & (size < 45) & (inside > 0.9 * stats[:, 4])
    small[0] = False
    ok = small & (alone > 0.6 * stats[:, 4])
    maybe = small & ~ok & (alone > 0.2 * stats[:, 4])
    # The rest of the same row goes along, even where it crosses a drawn line.
    pending = list(np.flatnonzero(ok))
    while pending:
        x, y, w, h = stats[pending.pop()][:4]
        for k in np.flatnonzero(maybe):
            a, b, c, d = stats[k][:4]
            if max(a - x - w, x - a - c) < 24 and max(b - y - h, y - b - d) < 6:
                maybe[k], ok[k] = False, True
                pending.append(k)
    # A wide patch lets another edition supply whole strokes.
    return qa.grow(ok[labels], 14) & area


def bold_marks(source, image, guide, area, reach=None):
    """Large ? and ! of the source which OCR did not report with their word.

    They are thick, separate shapes, and English shows a much lighter tone there.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((source < 128).astype("uint8"))
    size = np.maximum(stats[:, 2], stats[:, 3])
    inside = np.bincount(labels[area], minlength=n)
    around = inside if reach is None else np.bincount(labels[reach], minlength=n)
    ok = (stats[:, 4] >= 120) & (size < 95) & (around > 0.85 * stats[:, 4])
    ok[0] = False
    soft = [cv2.GaussianBlur(a, (0, 0), 3) for a in (source, guide)]
    for k in np.flatnonzero(ok):
        x, y, w, h = stats[k][:4]
        sl = np.s_[y : y + h, x : x + w]
        own = labels[sl] == k
        thick = cv2.distanceTransform(np.pad(own, 1).astype("uint8"), cv2.DIST_L2, 5).max()
        ok[k] = (thick >= 5 and (image[sl][own] < 128).mean() > 0.4
                 # Blurring lightens a small dot far more than a long stroke.
                 and soft[1][sl][own].mean() > soft[0][sl][own].mean() + (60 if max(w, h) > 30 else 30))
    sure = ok & (inside > 0.85 * stats[:, 4])
    # The dot of a mark can lie just below the detected block of text.
    for k in np.flatnonzero(ok & ~sure):
        x, y, w, h = stats[k][:4]
        sure[k] = any(
            a - 6 < x + w / 2 < a + c + 6 and -3 <= y - b - d < 0.5 * d and h < 0.6 * d
            for a, b, c, d in (stats[j][:4] for j in np.flatnonzero(sure)))
    return qa.grow(sure[labels], 14)


def text_blocks(text_src, detections):
    """Detected blocks of source text which hold recognised dialogue."""
    mask = np.zeros_like(text_src)
    for x, y, w, h, score, kind in detections:
        if kind not in (1, 2) or score < 0.32:
            continue
        sl = label_box((x, y, w, h), mask.shape, 10)
        if text_src[sl].mean() > 0.2:
            mask[sl] = True
    return mask


def release(source, guide, image, allowed, valid, lines, text_src, hard, suppressed, zone, exact=None,
            detections=None):
    """Restore clipped dialogue. Returns the released area and leftover source print."""
    blocked = ~allowed & valid & ~hard
    # Letters may stand right beside an effect. They only yield to its own ink box.
    # And only a line which is mostly printed already was clipped. Anything else
    # is an English label or misread brushwork the source page replaced.
    letters = clipped(guide, image, lines, allowed) & zone & ~allowed & valid
    letters &= ~(hard if exact is None else exact)
    image[letters] = guide[letters]
    # An English label can survive in part where its removal met a margin.
    foreign = qa.grow(text_src, 14)
    for label in suppressed:
        # Its outline and mending reach well past the letters. Where the source
        # had no text of its own, its art is complete.
        sl = label_box(label, image.shape, max(5, round(0.85 * min(label[2:4]))))
        stale = (cv2.absdiff(image[sl], source[sl]) > 6) & ~zone[sl]
        stale &= ~foreign[sl]
        image[sl][stale] = source[sl][stale]
    near = qa.grow(text_src, 45) & blocked & ~letters
    soft = [cv2.GaussianBlur(a.astype("f"), (0, 0), 2.2) for a in (image, guide)]
    # Allow for soft edges and a pixel of misalignment around real contours.
    kernel = np.ones((5, 5), "uint8")
    low, high = cv2.erode(soft[1], kernel), cv2.dilate(soft[1], kernel)
    # Even tone has no such edges, so a faint trace of a white outline shows.
    margin = np.where(high - low < 16, 8, 16)
    stale = near & ((soft[0] < low - margin) | (soft[0] > high + margin))
    # Leftover text is something the source shows and English does not. The
    # opposite, art without a foreign sound effect, is already right.
    stale &= variation(soft[0]) > 1.3 * variation(soft[1]) + 1
    if detections is not None:
        blocks = text_blocks(text_src, detections)
        stale &= blocks
        stale |= extra_marks(image, guide, near & blocks)
    stale = qa.grow(cv2.morphologyEx(stale.astype("uint8"), cv2.MORPH_OPEN,
                                     np.ones((3, 3), "uint8")) > 0, 5) & near
    if detections is not None:
        # These can lie further from the recognised words than the limit above.
        bold = bold_marks(source, image, guide, blocks & valid & ~hard, valid & ~hard)
        stale |= bold & valid & ~hard & ~zone
    # Good source print stays protected. Only leftovers are open for repair.
    return letters | stale, stale


def mend_letters(guide, image, allowed, lines, zone):
    """Undo art repairs which ran through lettering that nobody recognised.

    Only a line with visibly missing strokes goes back to the English print.
    """
    mended = np.zeros_like(allowed)
    near = np.ones((3, 3), "uint8")
    for text, (x, y, u, v), poly, h in lines:
        if sum(c.isalpha() for c in text) < 2:
            # An unread row can be foreign brushwork.
            continue
        m = round(0.6 * h)
        sl = np.s_[max(0, y - m) : v + m, max(0, x - m) : u + m]
        g, o, z = guide[sl], image[sl], zone[sl] & allowed[sl]
        area = np.zeros_like(g)
        shift = (x - sl[1].start, y - sl[0].start)
        cv2.fillConvexPoly(area, np.asarray(poly, "int32") + shift, 1)
        light = np.median(g[area > 0]) < 90 if area.any() else False
        if light:
            # Pale words on black. The whole strip is lettering and plain ink.
            low, high = cv2.erode(g, near), cv2.dilate(g, near)
            wrong = ((o < low.astype(int) - 60) | (o > high.astype(int) + 60)) & (area > 0)
            z = (area > 0) & allowed[sl]
            core = (area > 0) & (g > 160)
        else:
            core = z & (g < 90)
            # Thin sharp letters can sit a pixel beside the soft scan. Ink is
            # only missing where there is none close by either.
            wrong = core & (cv2.erode(o, near) > 150)
        if core.sum() < 20 or wrong.sum() < 0.04 * core.sum():
            continue
        o[z] = g[z]
        if light:
            o[z] = np.clip((g[z].astype("f") - 26) * 1.28, 0, 255).astype("uint8")
        mended[sl] |= z
    return mended


def plain_areas(source, guide, image, allowed, zone, text_src):
    """Where a caption was removed and English shows bare paper or solid black, print that."""
    touched = qa.grow((cv2.absdiff(image, source) > 3), 4) | qa.grow(text_src, 6)
    free = touched & allowed & ~qa.grow(zone, 1)
    kernel = np.ones((9, 9), "uint8")
    low = cv2.erode(guide, kernel, borderType=cv2.BORDER_REPLICATE)
    high = cv2.dilate(guide, kernel, borderType=cv2.BORDER_REPLICATE)
    paper = free & (low > 243) & (image < 255)
    # Slivers of removed letters beside a panel border.
    near = cv2.erode(guide, np.ones((3, 3), "uint8"), borderType=cv2.BORDER_REPLICATE)
    paper |= free & (near > 236) & (image < 215)
    black = free & (high < 14) & (image > 0)
    # Another edition's print can leave solid ink slightly grey.
    solid = cv2.dilate(guide, np.ones((3, 3), "uint8"), borderType=cv2.BORDER_REPLICATE) < 62
    # Dark, textured art is not solid ink. A title's glow may lie over it, so
    # anything lighter than grey needs solid black all around in English.
    wide = cv2.dilate(cv2.GaussianBlur(guide, (0, 0), 1), np.ones((13, 13), "uint8"),
                      borderType=cv2.BORDER_REPLICATE) < 36
    ink = free & solid & (image > 0) & ((image < 110) | wide)
    image[paper], image[black | ink] = 255, 0
    return paper | black | ink


def without_labels(source, guide, suppressed, zone, text_src):
    """The English page as a reference for art, without labels which were left out."""
    page = guide.copy()
    soft = cv2.GaussianBlur(source, (0, 0), 1.2)
    # The source page is no reference where it carries dialogue of its own.
    keep = zone | qa.grow(text_src, 14)
    for label in suppressed:
        sl = label_box(label, guide.shape, max(5, round(0.85 * min(label[2:4]))))
        part = ~keep[sl]
        page[sl][part] = soft[sl][part]
    return page


def straight_rules(source, guide, image, allowed, text_src):
    """Redraw the outer edge of a level panel border which a caption covered.

    The intact part of the same border in the source gives its exact profile.
    """
    used = np.zeros_like(allowed)
    covered = qa.grow(text_src, 8)
    for turn in (False, True):
        s, g, o, a, c, w = (m.T if turn else m for m in (source, guide, image, allowed, covered, used))
        run = cv2.morphologyEx((g < 110).astype("uint8"), cv2.MORPH_OPEN, np.ones((1, 181), "uint8"))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(run)
        for x, y, width, tall, _ in stats[1:]:
            if tall > 9 or y < 12 or y + tall + 12 > len(g):
                continue
            columns = np.arange(x + 3, x + width - 3)
            for side in (-1, 1):
                # Six rows out into the gutter, and two into the border itself.
                edge = y if side < 0 else y + tall - 1
                rows = np.arange(edge - 6, edge + 2) if side < 0 else np.arange(edge - 1, edge + 7)
                outside = rows[:3] if side < 0 else rows[-3:]
                if (g[outside][:, columns] > 243).mean() < 0.97:
                    continue
                band = np.ix_(rows, columns)
                hidden = c[band].any(0)
                clean = ~hidden & (np.abs(o[band].astype(int) - s[band]).max(0) < 3)
                if clean.sum() < 60 or not hidden.any():
                    continue
                profile = np.median(s[band][:, clean], axis=1)
                # A sloped or hand drawn border has no single profile.
                if np.abs(s[band][:, clean].astype("f") - profile[:, None]).mean() > 14:
                    continue
                fix = hidden & a[band].all(0)
                for j in np.flatnonzero(fix):
                    o[rows, columns[j]] = np.rint(profile)
                    w[rows, columns[j]] = True
    return used


def even_screens(source, guide, image, allowed, zone, repaired, api):
    """Lay the page's own dot screen over patches which only show blurred tone."""
    g = guide.astype("f")
    tone = cv2.GaussianBlur(g, (0, 0), 2)
    slope = cv2.morphologyEx(tone, cv2.MORPH_GRADIENT, np.ones((7, 7), "uint8"))
    changed = cv2.blur(cv2.absdiff(source, image), (7, 7)) > 12
    gap = (slope < 23) & (tone > 130) & (tone < 238) & changed & allowed & ~repaired
    gap &= ~qa.grow(zone, 1)
    gap = cv2.morphologyEx(gap.astype("uint8"), cv2.MORPH_OPEN, np.ones((5, 5), "uint8")) > 0
    if gap.sum() < 320:
        return np.zeros_like(gap)
    used = np.zeros_like(gap)
    # The screen fit handles areas up to 384 px. Wide captions go in pieces.
    ys, xs = np.nonzero(gap)
    for top in range(ys.min(), ys.max() + 1, 240):
        for left in range(xs.min(), xs.max() + 1, 240):
            part = np.zeros_like(gap)
            cell = np.s_[top : top + 240, left : left + 240]
            part[cell] = gap[cell]
            if part.sum() < 50:
                continue
            dots, covered = api.phase_screens(source.astype("f"), g, part, changed | zone, radius=145)
            image[covered] = dots[covered].round().clip(0, 255)
            used |= covered
    return used


def unread(guide, lines, reader=None):
    """Rows of lettering beside known lines which OCR did not report.

    Returns new lines. The text is empty unless a second engine reads it reliably.
    """
    known = np.zeros_like(guide, bool)
    rows = []
    for text, (x, y, u, v), poly, h in lines:
        q = np.asarray(poly, "int32") + (x, y)
        line = np.zeros_like(guide)
        cv2.fillConvexPoly(line, q, 1)
        known |= line > 0
        a, b = q.min(0)
        c, d = q.max(0)
        if 12 <= h <= 60 and c - a > d - b:
            rows.append((a, b, c, d, h))
    n, labels, stats, centers = cv2.connectedComponentsWithStats((guide < 128).astype("uint8"))
    covered = np.bincount(labels[known], minlength=n)
    found = []
    for a, b, c, d, h in rows:
        # The rows above and below, and the rest of this one.
        for x0, x1, yy in ((a - 2 * h, c + 2 * h, (b + d) / 2 - 1.12 * h),
                           (a - 2 * h, c + 2 * h, (b + d) / 2 + 1.12 * h),
                           (a - 4 * h, a, (b + d) / 2), (c, c + 4 * h, (b + d) / 2)):
            ids = [k for k in np.flatnonzero(
                       (abs(centers[:, 1] - yy) < 0.35 * h) & (centers[:, 0] > x0) & (centers[:, 0] < x1))
                   if k and covered[k] < 0.3 * stats[k, 4]
                   and 0.45 * h < stats[k, 3] < 1.25 * h and 0.08 * h < stats[k, 2] < 1.5 * h]
            if len(ids) < 2:
                continue
            ids.sort(key=lambda k: stats[k, 0])
            # Letters of one row share their size and follow each other closely.
            run = [ids[0]]
            for k in ids[1:]:
                gap = stats[k, 0] - stats[run[-1], 0] - stats[run[-1], 2]
                if gap < 1.1 * h:
                    run.append(k)
                elif len(run) < 2:
                    run = [k]
            size = stats[run, 3]
            if len(run) < 2 or size.max() > 1.35 * size.min():
                continue
            ink = np.isin(labels, run)
            x, y, w, t = cv2.boundingRect(ink.astype("uint8"))
            pad = round(0.5 * h)
            sl = np.s_[max(0, y - pad) : y + t + pad, max(0, x - pad) : x + w + pad]
            own = ink[sl]
            rim = qa.grow(own, 3) & ~qa.grow(own, 1)
            # Art has no even white outline, lettering over art always has.
            if (guide[sl][rim] > 190).mean() < 0.8:
                continue
            box = (sl[1].start, sl[0].start, min(guide.shape[1], x + w + pad), min(len(guide), y + t + pad))
            lx, ly = x - box[0], y - box[1]
            m = 3
            poly = np.array([[lx - m, ly - m], [lx + w + m, ly - m], [lx + w + m, ly + t + m], [lx - m, ly + t + m]])
            if any(abs(box[0] - f[1][0]) < h and abs(box[1] - f[1][1]) < 0.5 * h for f in found):
                continue
            text = reader(guide[sl], poly) if reader else ""
            # Dots after the last letter belong to the row.
            dots = [k for k in np.flatnonzero(
                        (centers[:, 0] > x + w) & (centers[:, 0] < x + w + 1.4 * h)
                        & (abs(stats[:, 1] + stats[:, 3] - y - t) < 0.2 * h))
                    if k and 4 <= stats[k, 4] and max(stats[k, 2:4]) < 0.3 * h
                    and min(stats[k, 2:4]) > 0.06 * h]
            fused = [k for k in np.flatnonzero(
                         (centers[:, 0] > x + w) & (centers[:, 0] < x + w + 1.4 * h)
                         & (abs(stats[:, 1] + stats[:, 3] - y - t) < 0.2 * h))
                     if k and stats[k, 3] < 0.3 * h and stats[k, 2] > 1.5 * stats[k, 3]]
            if fused or len(dots) == 2:
                # Dots which ran together could be typeset as a wrong mark.
                text = ""
            if len(dots) in (1, 3) and not fused:
                end = max(stats[k, 0] + stats[k, 2] for k in dots)
                poly[1:3, 0] = end - box[0] + m
                box = (*box[:2], min(guide.shape[1], end + pad), box[3])
                text += "." * len(dots) if text and text[-1].isalpha() else ""
            # Plain numbers only. The box is saved in the JSON report.
            found.append((text, tuple(map(int, box)), poly, float(t + 2 * m)))

    def part_of_row(row):
        # Half a row must never be set alone. Its rest would stay soft beside it.
        x, y, u, v = row[1]
        return any(o is not row and o[1][0] < u and o[1][2] > x and abs(o[1][1] - y) < 0.5 * row[3]
                   and o[1][2] - o[1][0] > u - x for o in found)

    return [f for f in found if not part_of_row(f)]


def read_row(crop, poly):
    """A transcript both scales agree on, made of ordinary words only."""
    import second_reader

    if not second_reader.available():
        return ""
    reads = set(second_reader.tesseract([second_reader.crop(crop, poly, s) for s in (3, 2)]))
    plain = {second_reader.plain(r) for r in reads}
    text = min(reads, key=len)
    words = re.findall(r"[A-Za-z']+", text)
    if (len(plain) != 1 or not words or not re.fullmatch(r"[A-Za-z .,'!?-]+", text)
            or not ordinary(words)):
        return ""
    return text


def glyph_reader(typesetter):
    """Read a short row letter by letter against the series' own dialogue fonts.

    General OCR fails on two or three letters over art. Separate, well printed
    capitals can be compared with the font directly, and must form a known word.
    """
    from block_type import dialogue_pool
    from vector_type import cosine

    faces = [f for group in dialogue_pool(typesetter).values() for f in group]
    faces = faces or [(typesetter.fonts, i) for i in range(len(typesetter.fonts.faces))]

    def read(crop, poly):
        text = read_row(crop, poly)
        if text:
            return text
        x0, y0 = np.min(poly, axis=0)
        x1, y1 = np.max(poly, axis=0)
        n, labels, stats, centers = cv2.connectedComponentsWithStats((crop < 128).astype("uint8"))
        ids = sorted((k for k in range(1, n) if x0 < centers[k][0] < x1 and y0 < centers[k][1] < y1
                      and stats[k, 3] > 0.6 * (y1 - y0)), key=lambda k: stats[k, 0])
        if not 2 <= len(ids) <= 12:
            return ""
        tall = np.median([stats[k, 3] for k in ids])
        breaks = [i for i in range(1, len(ids))
                  if stats[ids[i], 0] - stats[ids[i - 1], 0] - stats[ids[i - 1], 2] > 0.3 * tall]
        best = None
        for fonts, face in faces:
            word, scores, margins = "", [], []
            for k in ids:
                x, y, w, h = stats[k][:4]
                ink = np.where(labels[y : y + h, x : x + w] == k, 255 - crop[y : y + h, x : x + w], 0)
                ranked = {}
                for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                    for form in (ch, ch.lower()):
                        if form not in fonts.chars[face]:
                            continue
                        a = fonts.glyph(face, form)[0]
                        gx, gy, gw, gh = cv2.boundingRect(a)
                        if not gw or not 0.6 < (w / h) / (gw / gh) < 1.6:
                            continue
                        a = cv2.resize(a[gy : gy + gh, gx : gx + gw], (int(w), int(h)), interpolation=cv2.INTER_AREA)
                        a = cv2.GaussianBlur(a.astype("f"), (0, 0), 0.9)
                        ranked[ch] = max(ranked.get(ch, 0), cosine(a, ink.astype("f")))
                order = sorted(ranked, key=ranked.get, reverse=True)
                if not order:
                    break
                word += order[0]
                scores.append(ranked[order[0]])
                margins.append(ranked[order[0]] - (ranked[order[1]] if len(order) > 1 else 0))
            if len(word) == len(ids):
                cuts = [0, *breaks, len(ids)]
                word = " ".join(word[a:b] for a, b in zip(cuts, cuts[1:]))
            if len(word.replace(" ", "")) == len(ids) and (best is None or np.mean(scores) > best[0]):
                best = np.mean(scores), min(scores), min(margins), word
        if best and best[0] > 0.9 and best[1] > 0.86 and best[2] > 0.05 and ordinary(best[3].split()):
            return best[3]
        return ""

    return read
