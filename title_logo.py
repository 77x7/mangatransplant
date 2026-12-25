"""Print the English series logo and remove the logo of the source edition.

The Portuguese pages carry the Japanese logo at a place of its own. Neither OCR reads a
drawn logo reliably, so it is found by its shape beside the author's or chapter's line.
"""

import re

import cv2
import numpy as np

import visual_qa as qa

CREDIT = re.compile(r"(?:^|[^A-Za-z])[Bb]y ?[A-Z][a-z]+|^\s*(?:Chapter|Story|Mission|Hunt)\s*\d+|[Ss]tory and [Aa]rt")


def solid(page):
    kernel = np.ones((5, 5), "uint8")
    return cv2.morphologyEx((page < 72).astype("uint8"), cv2.MORPH_OPEN, kernel) > 0


def rows(ink, least, most):
    """Clusters of heavy strokes which form one wide row, as a logo does."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    ok = (stats[:, 3] >= 0.45 * least) & (stats[:, 3] <= most) & (stats[:, 4] >= 120)
    ok[0] = False
    big = ok[labels]
    reach = max(9, round(0.5 * least)) | 1
    m, groups, boxes, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(big.astype("uint8"), np.ones((5, reach), "uint8")))
    found = []
    for k in range(1, m):
        own = big & (groups == k)
        x, y, w, h = cv2.boundingRect(own.astype("uint8"))
        fill = own[y : y + h, x : x + w].mean()
        if least <= h <= most and w >= 3.2 * h and 0.28 < fill < 0.88:
            found.append((x, y, x + w, y + h, own))
    return found


def distance(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return float(np.hypot(dx, dy))


def find(source, guide, en_words):
    """The English logo and the source's logo as (x, y, u, v, ink), either may be None."""
    credits = []
    for cx, cy, w, h, text in (tuple(q)[:5] for q in en_words):
        if CREDIT.search(str(text)):
            credits.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, h))
    if not credits:
        return None, None
    line = float(np.median([c[4] for c in credits]))
    most = 5.5 * line
    # Heavy strokes at the same place in the source are drawing, not a logo.
    heavy = solid(source)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid(guide).astype("uint8"))
    shared = np.bincount(labels[qa.grow(heavy, 1)], minlength=n) / np.maximum(1, stats[:, 4])
    stroke = shared < 0.8
    stroke[0] = False
    english = [r for r in rows(stroke[labels], 1.25 * line, most)
               if min(distance(r, c) for c in credits) < 2.2 * line]
    if not english:
        return None, None
    logo = max(english, key=lambda r: r[4].sum())
    # A last letter over dark art looks shared. It still fits the row exactly.
    x, y, u, v, ink = logo
    tall = v - y
    for _ in range(3):
        for k in range(1, n):
            a, b, w, h = stats[k][:4]
            if (b >= y - 0.08 * tall and b + h <= v + 0.08 * tall and h > 0.4 * tall and w < 1.4 * tall
                    and stats[k, 4] >= 120 and max(a - u, x - a - w) < 0.25 * tall):
                ink = ink | (labels == k)
                x, u = min(x, a), max(u, a + w)
    logo = (int(x), y, int(u), v, ink)
    # Whole strokes count when part of them stands where English is light. The glow
    # around a logo keeps its strokes apart even from dark art.
    only = heavy & (cv2.GaussianBlur(guide, (0, 0), 2) > 110)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(heavy.astype("uint8"))
    share = np.bincount(labels[only], minlength=n) / np.maximum(1, stats[:, 4])
    stroke = (share > 0.12) & (stats[:, 3] <= most) & (stats[:, 2] <= 2 * most)
    stroke[0] = False
    foreign = [r for r in rows(stroke[labels], 1.25 * line, most)
               if distance(r, logo) < 4 * line and only[r[4]].mean() > 0.25]
    return logo, max(foreign, key=lambda r: r[4].sum()) if foreign else None


def replace(source, guide, image, en_words, prints, valid, keep_lines, api):
    """Returns the changed area and a record, or an empty mask when nothing is wrong."""
    from margin_repair import even_screens
    from page_audit import borrow, excess, sharpened
    from print_mosaic import restore

    nothing = np.zeros(image.shape, bool)
    logo, foreign = find(source, guide, en_words)
    if logo is None:
        return nothing, None
    x, y, u, v, ink = logo
    wrong = (image[ink] > 140).mean()
    if wrong < 0.05 and foreign is None:
        return nothing, None
    # The logo keeps ragged edges and scratches. Take the printed shape with its rim.
    box = np.zeros(image.shape, bool)
    box[max(0, y - 8) : v + 8, max(0, x - 10) : u + 10] = True
    # Where both logos overlap, pieces of the letters looked shared and are missing
    # from the ink. Every dark shape which lies in this box belongs to the logo.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((guide < 150).astype("uint8"))
    inside = np.bincount(labels[box], minlength=n) / np.maximum(1, stats[:, 4])
    heavy = np.bincount(labels[solid(guide)], minlength=n) >= 40
    whole = (inside > 0.95) & (stats[:, 4] >= 80) & heavy
    whole[0] = False
    letters = (qa.grow(ink, 4) & (guide < 150) & box) | whole[labels]
    ink = ink | (whole[labels] & solid(guide))
    near = cv2.distanceTransform((~letters).astype("uint8"), cv2.DIST_L2, 5)
    light = [float(guide[(near > r) & (near <= r + 1) & valid].mean()) for r in range(1, 14)]
    peak = int(np.argmax(light[:8]))
    rim = next((r for r in range(peak, 13) if light[r] < light[peak] - 22), min(peak + 3, 12))
    zone = near <= rim + 1
    area = zone & box
    if foreign is not None:
        a, b, c, d, _ = foreign
        # Its glow fades out over some distance, and small art around it is hidden too.
        glow = np.zeros_like(area)
        glow[max(0, b - 26) : d + 26, max(0, a - 34) : c + 34] = True
        area |= glow
    area &= valid & ~qa.grow(keep_lines & ~letters, 1)
    bare = valid & ~qa.grow(area, 12) & (np.abs(excess(source, guide)) == 0)
    img = image.copy()
    back = area & ~zone
    img[back] = np.rint(sharpened(guide, source, bare)[back]).clip(0, 255)
    done = np.zeros_like(area)
    if back.sum() > 200:
        # Other editions set their own logo elsewhere, so parts of the art are bare there.
        clear = [(p, ok & ~heavy_type(p, guide), ok) for p, _, ok in prints]
        done, _ = restore(source, guide, img, back, [], ~qa.grow(area, 2), lambda: clear,
                          api.match_caption_print, back)
        agree = np.abs(excess(img, guide)) == 0
        done &= agree
        img[back & ~done] = np.rint(sharpened(guide, source, bare)[back & ~done]).clip(0, 255)
        done |= even_screens(source, guide, img, back & ~done, zone, done, api)
        g = cv2.GaussianBlur(guide, (0, 0), 3)
        real = valid & (~area | done) & ~zone & ~qa.grow(g < 60, 5)
        done |= borrow(img, guide, back & ~done, real)
    face = np.clip((guide.astype("f") - 95) * 2.6 + 40, 0, 255)
    weight = np.clip((rim + 1 - near) / 2, 0, 1)
    layer = np.where(near < max(2.2, rim * 0.5), face, 255)
    own = zone & area
    img[own] = np.rint(img * (1 - weight) + layer * weight).clip(0, 255).astype("uint8")[own]
    # Old ink must not show through at the edge of the glow.
    # Light dot screens are nearly as bright, so only pure white around it counts.
    bright = cv2.erode(guide, np.ones((3, 3), "uint8")) > 241
    img[area & bright & (near <= rim + 4) & ~qa.grow(ink, 1)] = 255
    before, after = (float(np.abs(excess(p, guide))[area].sum()) for p in (image, img))
    if after > before:
        return nothing, None
    image[area] = img[area]
    return area, dict(english=[int(q) for q in (x, y, u, v)],
                      source=None if foreign is None else [int(q) for q in foreign[:4]],
                      rim=int(rim), background=int(back.sum()), print=int((done & back).sum()))


def heavy_type(page, guide):
    """Large lettering of another edition with its glow, which English does not show."""
    only = solid(page) & (cv2.GaussianBlur(guide, (0, 0), 2) > 110)
    return qa.grow(cv2.morphologyEx(only.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 41), "uint8")) > 0, 26)


def shaded(guide, source):
    """Where English shows a logo in shades of grey, such as Ichi the Witch, or an empty mask.

    It is one wide patch of middle tones which the source does not have. The drawing may touch its rim.
    """
    found = np.zeros(guide.shape, bool)
    height = len(guide)
    page = guide.astype("f")
    soft = cv2.GaussianBlur(page, (0, 0), height / 1000)
    far = np.abs(cv2.GaussianBlur(page, (0, 0), height / 400)
                 - cv2.GaussianBlur(source.astype("f"), (0, 0), height / 400)) > 22
    grey = (far & (soft > 60) & (soft < 238)).astype("uint8")
    block = np.ones((9, 9), "uint8")
    grey = cv2.morphologyEx(cv2.morphologyEx(grey, cv2.MORPH_CLOSE, block), cv2.MORPH_OPEN, block)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grey)
    for k in range(1, n):
        x, y, w, h = stats[k][:4]
        if not 0.03 * height < h < 0.12 * height or w <= max(2.6 * h, 0.15 * height):
            continue
        sl = np.s_[y : y + h, x : x + w]
        shape = (labels[sl] == k).astype("uint8")
        edges = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        whole = cv2.drawContours(np.zeros_like(shape), edges, -1, 1, cv2.FILLED) > 0
        tones, dark = page[sl][whole], (soft[sl][whole] < 140).mean()
        # Lettering has little between black and white, and a dot screen has no dark rim.
        if whole.mean() > 0.4 and 0.1 < dark < 0.65 and ((tones > 70) & (tones < 235)).mean() > 0.7:
            found[sl] |= whole
    return found


def print_shaded(image, guide, source):
    """Returns the page with such a logo as English prints it, and the changed area.

    Its shades are no dot screen, and no other edition has them, so the enlarged scan is the best print.
    """
    logo = shaded(guide, source)
    if not logo.any():
        return image, logo
    page = guide.astype("f")
    crisp = np.clip(page * 2.2 - cv2.GaussianBlur(page, (0, 0), len(page) / 1100) * 1.2, 0, 255)
    # The rim fades into the tone around it.
    reach = len(page) / 260
    away = cv2.distanceTransform((~logo).astype("uint8"), cv2.DIST_L2, 5)
    weight = np.clip(1 - (away - reach / 4) / reach, 0, 1)
    out = np.rint(image * (1 - weight) + crisp * weight).clip(0, 255).astype("uint8")
    return out, weight > 0
