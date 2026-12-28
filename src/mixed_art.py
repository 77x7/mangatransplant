"""Pictures which two editions print differently, such as one on a screen whose scan lines moved.

There the foreign print cannot be cleaned of its text piece by piece: what is taken over from English
and what stays do not fit together, and the page shows neither drawing.
"""

import cv2
import numpy as np

GARBLED = 400  # Pixels. Clean pages have up to about 100, broken pictures 2,000 and more.


BROKEN = 2000  # So much of it before the repair, and patching will not do.


DRAWN = 15000  # Pixels without lettering, about an effect of the size of a balloon.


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


def blended(ours, ref, area):
    """Our page with this area taken from the other one, without a hard edge."""
    share = soft(cv2.erode(area.astype("uint8"), np.ones((3, 3), "uint8")), 1)
    return np.where(area, np.rint(share * ref + (1 - share) * ours), ours).clip(0, 255).astype("uint8")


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
    return blended(ours, ref if sharp is None else sharp, area), area
