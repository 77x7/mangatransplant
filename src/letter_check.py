"""Compare each typeset letter with the English print, to find a wrong one such as TCUCH for TOUCH."""

import cv2
import numpy as np

import native

ALIKE = 0.3, 0.45  # Two prints of one letter differ less than this, or at least by its form.
OTHER_FONT = 0.215  # 827 good lines of two series stay under 0.205, an italic for a bold reaches 0.245.
SMALL_FONT = 0.26  # Small print is soft, which alone makes 0.24.
SIGMAS = (0.0, 0.6, 0.9, 1.2, 1.6, 2.0, 2.5)


def level(patch):
    """Ink from 0 to 1, whatever the greys of this print."""
    black, white = np.percentile(patch, 4), np.percentile(patch, 92)
    return None if white - black < 70 else np.clip((white - patch.astype("f")) / (white - black), 0, 1).astype("f")


def fit(letter, print_, own, other, reach):
    """The largest local disagreement of one letter with the print, at its best place."""
    found = cv2.matchTemplate(print_, letter, cv2.TM_SQDIFF, mask=own)
    _, _, (x, y), _ = cv2.minMaxLoc(found)
    if (gap := native.letter_fit(letter, print_, own, other, x, y)) is not None:
        return gap
    h, w = letter.shape
    best = None
    shift = lambda a, x, y: cv2.warpAffine(a, np.float32([[1, 0, -x], [0, 1, -y]]), (w, h),
                                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # The best whole step, then parts of a pixel.
    for dy in (-0.5, 0.0, 0.5):
        for dx in (-0.5, 0.0, 0.5):
            gap = (letter - shift(print_, x + dx, y + dy)) * own * (1 - shift(other, x + dx, y + dy))
            if best is None or (gap ** 2).sum() < best[0]:
                best = (gap ** 2).sum(), gap
    return best[1]


def disagreement(part, near, own, other, h, reach):
    k = max(3, round(0.16 * h)) | 1
    return float(np.abs(cv2.blur(fit(part, near, own, other, reach), (k, k))).max())


def letters(ours, ref, record, reach=5):
    """The letters of a line as dicts: disagreement, box, own ink, the print around it, line height."""
    x, y, u, v = (max(0, int(c)) for c in record["box"])
    h = v - y
    m = reach + 6
    if x < m or y < m or v + m > ours.shape[0] or u + m > ours.shape[1] or h < 12:
        return []
    mine, print_ = ours[y - m : v + m, x - m : u + m], ref[y - m : v + m, x - m : u + m].astype("uint8")
    if record.get("white"):
        mine, print_ = 255 - mine, 255 - print_
    ink, there = level(mine), level(print_)
    if ink is None or there is None:
        return []
    # English is softer. The whole line tells by how much.
    soft = [ink if s == 0 else cv2.GaussianBlur(ink, (0, 0), s) for s in SIGMAS]
    ink = min(soft, key=lambda a: float(((a - there) ** 2).mean()))
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mine < 140).astype("uint8"))
    _, printed, sizes, _ = cv2.connectedComponentsWithStats((there > 0.45).astype("uint8"))
    out, r = [], reach + 2
    for k, (a, b, w, d, area) in enumerate(stats[1:].tolist(), 1):
        if not (0.3 * h < d < 1.1 * h and w < 2.2 * h and area > 0.02 * h * h):
            continue
        if a < r or b < r or a + w + r > ink.shape[1] or b + d + r > ink.shape[0]:
            continue
        part, near = ink[b - 2 : b + d + 2, a - 2 : a + w + 2], there[b - r : b + d + r, a - r : a + w + r]
        # The next letters may stand a little nearer or further away.
        ids = labels[b - 2 : b + d + 2, a - 2 : a + w + 2]
        others, mine_ = ((ids > 0) & (ids != k)).astype("uint8"), (ids == k).astype("uint8")
        own = 1 - cv2.dilate(others, np.ones((7, 7), "uint8")) | cv2.dilate(mine_, np.ones((3, 3), "uint8"))
        own = own.astype("f")
        ids = printed[b - r : b + d + r, a - r : a + w + r]
        # A letter of the print counts where most of it stands. The print can also join two.
        inside = np.bincount(ids[3:-3, 3:-3].ravel(), minlength=len(sizes))
        beside = inside < 0.5 * sizes[:, 4]
        beside[0] = False
        other = cv2.dilate(beside[ids].astype("uint8"), np.ones((5, 5), "uint8")).astype("f")
        out.append(dict(off=disagreement(part, near, own, other, h, reach), part=part, near=near, own=own,
                        other=other, height=h,
                        box=[x - m + a, y - m + b, x - m + a + w, y - m + b + d]))
    named = [c.upper() for c in record.get("reading") or record["text"] if c.isalnum() or c in "!?&"]
    out.sort(key=lambda t: t["box"][0])
    for i, t in enumerate(out):
        t["letter"] = named[i] if len(named) == len(out) else None
    return out


def rivals(letter, pool, reach=5):
    """How well the page's other letters fit this place in the print: (the same letter, another one)."""
    best, (h, w) = [9.0, 9.0], letter["part"].shape
    for other in pool:
        a, b = other["part"].shape
        if other is letter or abs(a - h) > 2 or abs(b - w) > max(3, 0.3 * w):
            continue
        part = other["part"] if (a, b) == (h, w) else cv2.resize(other["part"], (w, h), interpolation=cv2.INTER_LINEAR)
        # Names can be wrong or missing, so the shapes decide with them. Fonts have two forms of a letter.
        named = None not in (other["letter"], letter["letter"])
        same = named and other["letter"] == letter["letter"]
        k = max(3, round(0.16 * letter["height"])) | 1
        unlike = float(np.abs(cv2.blur((part - letter["part"]) * letter["own"], (k, k)))[2:-2, 2:-2].max())
        if same and unlike > ALIKE[1]:
            continue
        kind = int(unlike > (ALIKE[1] if not named else ALIKE[0]) and not same)
        off = disagreement(part, letter["near"], letter["own"], letter["other"], letter["height"], reach)
        best[kind] = min(best[kind], off)
    return best




def slip(word, known):
    """Whether changing one letter makes this a real word, as TCUCH does for TOUCH. A name rarely does."""
    word = word.lower()
    return len(word) > 1 and any(word[:i] + c + word[i + 1 :] in known
                                 for i in range(len(word)) for c in "abcdefghijklmnopqrstuvwxyz")


def another_font(line, limit):
    """How much the letters of a line differ from the print, if no small error in their size explains it."""
    off = float(np.median([t["off"] for t in line]))
    for sx, sy in ((1, 1.04), (1, 1.08), (1, 0.96), (1.04, 1), (0.96, 1)):
        if off <= limit:
            break
        sized = []
        for t in line:
            h, w = t["part"].shape
            turn = np.float32([[sx, 0, (1 - sx) * w / 2], [0, sy, (1 - sy) * h / 2]])
            part = cv2.warpAffine(t["part"], turn, (w, h))
            sized.append(disagreement(part, t["near"], t["own"], t["other"], t["height"], 5))
        off = min(off, float(np.median(sized)))
    return off if off > limit else None


def wrong(ours, ref, records, unknown=()):
    """Typeset letters which the print contradicts, as findings.

    unknown holds the boxes of lines with a word which looks like a slip. There less evidence is enough,
    as long as another letter of the page explains the print much better.
    """
    lines = [(r, letters(ours, ref, r)) for r in records if r.get("accepted")]
    pool = [t for _, line in lines for t in line]
    unknown, found = {tuple(map(int, b)) for b in unknown}, []
    for r, line in lines:
        # One odd letter is a typo. Where they all differ a little, the font is another one.
        if len(line) >= 4 and (off := another_font(line, OTHER_FONT if line[0]["height"] >= 36 else SMALL_FONT)):
            found.append(dict(kind="wrong font", box=[int(k) for k in r["box"]], text=r.get("reading") or r["text"],
                              strength=round(off, 2), face=f"{r.get('family')} {r.get('face')}"))
        strange = tuple(map(int, r["box"])) in unknown
        for t in line:
            off = t["off"]
            if off <= (0.24 if strange else 0.4):
                continue
            same, other = rivals(t, pool)
            if (other < 0.75 * off and other < same or off > 0.45 and same > 0.3
                    or strange and off > 0.28 and min(same, other) < 0.75 * off):
                found.append(dict(kind="wrong letter", box=t["box"], text=r.get("reading") or r["text"],
                                  strength=round(off, 2), same=round(same, 2), other=round(other, 2),
                                  letter=t["letter"], strange=strange))
    return found
