"""Spots of a finished page which come from the English scan, because our own print failed there.

One bad drawing or line would otherwise cost the reader the whole sharp page. The spots are softer than
the print around them, but show just what English shows.
"""

from pathlib import Path

import cv2
import numpy as np

import label_type
import mixed_art

LARGEST = 0.25  # Share of a page. With more than this from English, the page is English in all but name.
WHOLE_PAGE = ("page size", "altered title page", "not aligned", "page left out")


def spots(ours, source, ref, seen, findings, records, reach):
    """What to take from English around the findings: what was changed there, and every line it touches."""
    changed = cv2.dilate((cv2.absdiff(ours, source) > 40).astype("uint8"), np.ones((9, 9), "uint8"))
    _, labels = cv2.connectedComponents(changed)
    area = np.zeros(ours.shape, bool)
    for f in findings:
        x, y, u, v = f["box"]
        wide = np.s_[max(0, y - reach) : v + reach, max(0, x - reach) : u + reach]
        near = np.s_[max(0, y - 8) : v + 8, max(0, x - 8) : u + 8]
        area[near] = True
        area[wide] |= np.isin(labels[wide], np.setdiff1d(labels[near], [0]))
    # Half a word in another print looks worse than all of it.
    for r in records:
        if r.get("box"):
            x, y, u, v = (max(0, int(c)) for c in r["box"])
            if area[y:v, x:u].any():
                area[max(0, y - 6) : v + 6, max(0, x - 6) : u + 6] = True
    area = cv2.morphologyEx(area.astype("uint8"), cv2.MORPH_CLOSE, np.ones((25, 25), "uint8"))
    # The lines of a screen do not meet between two editions, so a picture is mended as a whole or not.
    if area.any():
        n, labels = cv2.connectedComponents(mixed_art.pictures(source, ref, seen, area > 0).astype("uint8"))
        size, hit = np.bincount(labels.ravel(), minlength=n), np.bincount(labels[area > 0], minlength=n)
        words = np.zeros(area.shape, bool)
        for r in records:
            if r.get("box"):
                x, y, u, v = (max(0, int(c)) for c in r["box"])
                words[y:v, x:u] = True
        # A block of words differs everywhere as well, but its lines can be mended one by one.
        spoken = np.bincount(labels[words], minlength=n)
        whole = (size > mixed_art.DRAWN) & (hit > 0.5 * size) & (spoken < 0.25 * size)
        whole[0] = False
        area |= whole[labels].astype("uint8")
    # An island of the old page in the middle of what is mended would be a patch itself.
    n, labels, stats, _ = cv2.connectedComponentsWithStats((area == 0).astype("uint8"), connectivity=4)
    height, width = area.shape
    for k in range(1, n):
        x, y, w, h, size = (int(c) for c in stats[k])
        if x and y and x + w < width and y + h < height and size < 0.15 * area.sum():
            area[y : y + h, x : x + w][labels[y : y + h, x : x + w] == k] = 1
    return (area > 0) & seen


def same_print(source, ref, area):
    """The parts of the area in which the source edition shows just what English does, so no letters."""
    gap = np.abs(mixed_art.soft(source, 3) - mixed_art.soft(ref, 3))
    out = np.zeros(area.shape, bool)
    n, labels = cv2.connectedComponents(area.astype("uint8"))
    for k in range(1, n):
        part = labels == k
        if np.percentile(gap[part], 99) < 32:
            out |= part
    return out


def mended(ours, source, ref, seen, findings, records, reach=40, enlarged=None):
    """The page with those spots replaced, and which of them are from English. None if that is no small part.

    A spot without letters, which the sharp source edition prints the same way, is taken from there.
    """
    if any(f["kind"] in WHOLE_PAGE for f in findings):
        return None
    area = spots(ours, source, ref, seen, findings, records, reach)
    if not area.any() or area.mean() > LARGEST:
        return None
    sharp = same_print(source, ref, area)
    scan = as_dark(ref if enlarged is None else label_type.with_glow_of(enlarged, ref), ours, source, ref, seen & ~area)
    return mixed_art.blended(np.where(sharp, source, ours), scan, area & ~sharp), area & ~sharp


def as_dark(scan, ours, source, ref, apart):
    """The scan in the shades of the print on dark even ground, where it would be a darker patch. Apart from that it stays."""
    import retype

    shift, calm = retype.even_shift(ref, source, apart & (cv2.absdiff(ours, source) < 24))
    dark = calm & (mixed_art.soft(ref, 8) < 110) & (np.abs(shift) > 8)
    if not dark.any():
        return scan
    return np.rint(scan + mixed_art.soft(np.where(dark, shift, 0), 3)).clip(0, 255).astype("uint8")


def record(finished, name):
    """The file which says where a finished page shows the English scan."""
    return Path(finished) / "mended" / name


def expected(print_, ref, area):
    """The print a mended page is compared with. Around the spots it has to be as good as anywhere."""
    return mixed_art.blended(print_, ref, area)
