"""Pictures which two editions print differently, such as one on a screen whose scan lines moved.

There the foreign print cannot be cleaned of its text piece by piece: what is taken over from English
and what stays do not fit together, and the page shows neither drawing.
"""

import cv2
import numpy as np

GARBLED = 400  # Pixels. Clean pages have up to about 100, broken pictures 2,000 and more.


BROKEN = 2000  # So much of it before the repair, and patching will not do.


DRAWN = 15000  # Pixels without lettering, about an effect of the size of a balloon.


MOSTLY = 0.3  # Of a picture so much has to be the same drawing, or it is taken from English as a whole.


def soft(image, sigma):
    return cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)


def garbled(ours, source, ref, seen, boxes):
    """Where we changed the print and now agree with neither edition. boxes are those of all lettering."""
    changed = cv2.dilate((cv2.absdiff(ours, source) > 40).astype("uint8"), np.ones((5, 5), "uint8")) > 0
    free = seen.copy()
    for x, y, u, v in boxes:
        m = int(0.5 * (v - y))
        free[max(0, int(y) - m) : int(v) + m, max(0, int(x) - m) : int(u) + m] = False
    if not (changed & free).any():
        return np.zeros(ours.shape, bool)
    a, b, c = (soft(i, 3) for i in (source, ref, ours))
    return changed & free & (np.abs(c - b) > 20) & (np.abs(c - a) > 20)


def groups(mask, reach=61):
    """The mask in parts which lie apart, each with its box and size. Specks belong to none."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype("uint8"), np.ones((reach, reach), "uint8")))
    for k in range(1, n):
        own = mask & (labels == k)
        if (size := int(own.sum())) >= GARBLED:
            ys, xs = np.nonzero(own)
            yield own, [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], size


def found(ours, source, ref, seen, boxes):
    return [dict(kind="garbled art", box=box, text="", strength=size)
            for _, box, size in groups(garbled(ours, source, ref, seen, boxes))]


def pictures(source, ref, seen, mask):
    """The whole pictures around mask, as far as the editions differ there."""
    apart = (np.abs(soft(source, 1) - soft(ref, 1)) > 50) & seen
    dense = (cv2.blur(apart.astype("f"), (31, 31)) > 0.16).astype("uint8")
    dense = cv2.morphologyEx(dense, cv2.MORPH_CLOSE, np.ones((41, 41), "uint8"))
    _, labels = cv2.connectedComponents(dense)
    touched = np.setdiff1d(np.unique(labels[mask]), [0])
    whole = np.isin(labels, touched).astype("uint8")
    outlines, _ = cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(whole, outlines, -1, 1, -1)
    return whole > 0


def drawn_differently(source, ref, seen, boxes):
    """Large places in which the editions show different drawings: redrawn effects, signs, moved scan lines.

    Whatever is patched together there from both shows neither of them.
    """
    lettering = np.zeros(source.shape, bool)
    for x, y, u, v in boxes:
        m = int(0.7 * (v - y))
        lettering[max(0, int(y) - m) : int(v) + m, max(0, int(x) - m) : int(u) + m] = True
    n, labels = cv2.connectedComponents(pictures(source, ref, seen, seen).astype("uint8"))
    size = np.bincount(labels.ravel(), minlength=n)
    bare = np.bincount(labels[~lettering], minlength=n)
    large = (bare > DRAWN) & (bare > 0.4 * size)
    large[0] = False
    return large[labels]


def small_labels(source, ref, area):
    """Small English lettering which OCR missed, with its white outline: rows of like, free standing signs only English shows."""
    n, labels, stats, centers = cv2.connectedComponentsWithStats((ref < 110).astype("uint8"))
    signs = []
    for k in range(1, n):
        x, y, w, h, size = (int(c) for c in stats[k])
        if not (14 <= h <= 60 and 0.2 * h <= w <= 2.4 * h and size >= 1.2 * h) or not area[int(centers[k][1]), int(centers[k][0])]:
            continue
        own = (labels[y : y + h, x : x + w] == k).astype("uint8")
        ring = np.pad(own, 4)
        ring = (cv2.dilate(ring, np.ones((7, 7), "uint8")) - cv2.dilate(ring, np.ones((3, 3), "uint8"))) > 0
        place = np.s_[max(0, y - 4) : y + h + 4, max(0, x - 4) : x + w + 4]
        if ring.shape != ref[place].shape or (ref[place][ring] > 170).mean() < 0.75:
            continue
        # The print has other ink there, if it has any.
        if (source[y : y + h, x : x + w][own > 0] < 128).mean() < 0.55:
            signs.append((x, y, x + w, y + h, k))
    signs.sort()
    rows = []
    for sign in signs:
        x, y, u, v, _ = sign
        for row in rows:
            a, b, c, d, _ = row[-1]
            tall = max(v - y, d - b)
            if -0.3 * tall < x - c < 0.8 * tall and abs(y + v - b - d) < 0.8 * tall and min(v - y, d - b) > 0.7 * tall:
                row.append(sign)
                break
        else:
            rows.append([sign])
    lettering = np.zeros(n, bool)
    for row in rows:
        x, y, u, v = (f(s[i] for s in row) for i, f in enumerate((min, min, max, max)))
        # Two letters can touch, so the length of the row counts and not only their number.
        if len(row) >= 2 and u - x > 2 * (v - y):
            lettering[[s[4] for s in row]] = True
    return cv2.dilate(lettering[labels].astype("uint8"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0


def same_drawing(source, ref, area, boxes):
    """Where in this area both editions show the same drawing, whatever became of the lines of its screen.

    Averaged over two of its periods a screen is only a tone, and its place no longer matters. What still
    differs in large pieces is lettering or another drawing. There the print cannot stay.
    """
    tone = [cv2.blur(image.astype("f"), (9, 23)) for image in (source, ref)]
    apart = (np.abs(tone[0] - tone[1]) > 38) & area
    # Hatching differs in crumbs, an effect in one piece.
    dense = (cv2.blur(apart.astype("f"), (25, 25)) > 0.45).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(dense, np.ones((25, 25), "uint8")))
    large = stats[:, 4] > 2500
    large[0] = False
    other = cv2.dilate((large[labels] & cv2.dilate(apart.astype("uint8"), np.ones((9, 9), "uint8")) > 0).astype("uint8"),
                       np.ones((15, 15), "uint8")) > 0
    other = cv2.morphologyEx(other.astype("uint8"), cv2.MORPH_CLOSE, np.ones((25, 25), "uint8")) > 0
    other |= small_labels(source, ref, area)
    for x, y, u, v in boxes:
        m = int(0.6 * (v - y))
        other[max(0, int(y) - m) : int(v) + m, max(0, int(x) - m) : int(u) + m] = True
    return area & ~other


def blended(ours, ref, area):
    """Our page with this area taken from the other one, without a hard edge."""
    share = soft(cv2.erode(area.astype("uint8"), np.ones((3, 3), "uint8")), 1)
    return np.where(area, np.rint(share * ref + (1 - share) * ours), ours).clip(0, 255).astype("uint8")


def in_step(sharp, source, area, kept, boxes, reach=8, labels=None):
    """The English picture moved up or down by a few pixels where that joins the lines of its screen to those of the print.

    Editions print the lines of such a screen at other heights. Beside each other they would break off at the border.
    boxes of lettering and labels nobody read stay, since the type is set where the scan has it.
    """
    out = sharp.copy()
    fixed = np.zeros(area.shape, bool) if labels is None else labels.copy()
    for x, y, u, v in boxes:
        m = min(6, int(0.5 * (v - y)))
        fixed[max(0, int(y) - m) : int(v) + m, max(0, int(x) - m) : int(u) + m] = True
    moved = area & ~kept
    ys, xs = np.nonzero(moved)
    if not len(xs):
        return out
    rise = lambda image: image.astype("f") - cv2.blur(image.astype("f"), (1, 15))
    a, b = (cv2.blur(rise(image), (25, 1)) for image in (source, sharp))  # Along a row only its lines remain.
    side = 96
    for top in range(int(ys.min()), int(ys.max()) + 1, side):
        for left in range(int(xs.min()), int(xs.max()) + 1, side):
            cell = np.s_[top : top + side, left : left + side]
            if not moved[cell].any():
                continue
            wide = np.s_[max(reach, top - side // 2) : min(len(area) - reach, top + side + side // 2), max(0, left - side) : left + 2 * side]
            here = kept[wide]
            if here.sum() < 4000:
                continue
            p = a[wide][here]
            fit = []
            for dy in range(-reach, reach + 1):
                q = b[wide[0].start - dy : wide[0].stop - dy, wide[1]][here]
                fit.append(float((p * q).sum() / max(1.0, np.sqrt(float((p * p).sum()) * float((q * q).sum())))))
            best = int(np.argmax(fit))
            if fit[best] > 0.5 and fit[best] > fit[reach] + 0.1:
                dy = best - reach
                take = moved[cell] & ~fixed[cell]
                rows = np.clip(np.arange(top, top + take.shape[0]) - dy, 0, len(area) - 1)
                out[cell][take] = sharp[rows, left : left + side][take]
    return out


def as_soft(picture, source, area, kept):
    """The English picture as soft and as light as the print beside it. Drawn harder it would be a patch in it."""
    fine = lambda image: np.abs(image.astype("f") - soft(image, 1))
    near = kept & (cv2.dilate((area & ~kept).astype("uint8"), np.ones((121, 121), "uint8")) > 0)
    drawn = near & (soft(source, 4) < 245)
    if drawn.sum() < 5000:
        return picture
    looks = [soft(picture, sigma) if sigma else picture.astype("f") for sigma in (0, 0.5, 0.7, 0.9, 1.1)]
    aim = fine(source)[drawn].mean()
    best = min(looks, key=lambda image: abs(fine(image)[drawn].mean() - aim))
    # The same shares of black, grey and white as the print has there.
    ranks = np.linspace(0, int(drawn.sum()) - 1, 256).astype(int)
    own, at = np.unique(np.round(np.sort(best[drawn])[ranks], 1), return_index=True)
    given = np.sort(source[drawn].astype("f"))[ranks][at]
    # Black stays black and paper stays paper, whatever the share of them beside it is.
    inner = (own > 12) & (own < 243)
    toned = np.interp(best, np.r_[0, 6, own[inner], 249, 255], np.r_[0, 6, np.clip(given[inner], 6, 249), 249, 255])
    return np.clip(toned, 0, 255).astype("uint8")


def with_english_pictures(ours, source, ref, seen, boxes, sharp=None, first=None, alone=False):
    """Our page with each garbled picture taken from English as a whole.

    It is taken enlarged, or else as it was scanned. Sharpened, fine screen lines fall apart into beads.
    first is the page before any repair. Patches from English can hide there that the pictures differ,
    but the lines of the two still do not meet. alone tells that there is no further edition to show more.
    """
    area = np.zeros(ours.shape, bool)
    if first is not None:
        for own, _, size in groups(garbled(first, source, ref, seen, boxes)):
            if size >= BROKEN:
                area |= pictures(source, ref, seen, own)
    for own, _, _ in groups(garbled(ours, source, ref, seen, boxes)):
        area |= pictures(source, ref, seen, own)
    if alone and sharp is not None:
        area |= drawn_differently(source, ref, seen, boxes)
    if not area.any():
        return ours, area
    # Sharp print is better than any enlarged scan of the same drawing.
    kept = same_drawing(source, ref, area, boxes)
    if kept.sum() < MOSTLY * area.sum():
        # Scraps of print within a picture which English draws otherwise would only add borders to it.
        picture = ref if sharp is None else sharp
        if sharp is not None:
            # Around it both show the same drawing. That tells how hard and how dark this print is.
            same = seen & ~area & (np.abs(soft(source, 3) - soft(ref, 3)) < 14) & (cv2.absdiff(ours, source) < 24)
            picture = as_soft(picture, source, area, same)
        return blended(ours, picture, area), area
    picture = in_step(ref if sharp is None else sharp, source, area, kept, boxes,
                      labels=cv2.dilate(small_labels(source, ref, area).astype("uint8"), np.ones((9, 9), "uint8")) > 0)
    if sharp is not None and kept.any():
        picture = as_soft(picture, source, area, kept)
    return np.where(kept, source, blended(ours, picture, area)).astype("uint8"), area
