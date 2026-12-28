"""Real drawing from other language editions for art the main edition covers with lettering.

Every edition carries its lettering somewhere else. Where another one shows the drawing
itself, its print is better than anything put together from similar places of the page.
"""

import cv2
import numpy as np

import print_quilt

REACH = 3


def matched(print_, source, shared):
    """Another edition's print, filtered so that art both show looks like the source.

    Aligning resamples it, which softens its dots. The filter is fitted on this very page.
    Returns the print and its mean remaining difference, or None without enough shared art.
    """
    ys, xs = np.nonzero(shared)
    if len(ys) < 5000:
        return None
    pick = np.random.default_rng(0).choice(len(ys), min(len(ys), 60000), replace=False)
    ys, xs = ys[pick], xs[pick]
    wide = cv2.copyMakeBorder(print_.astype("f"), *[REACH] * 4, cv2.BORDER_REPLICATE)
    size = 2 * REACH + 1
    rows = np.stack([wide[ys + a, xs + b] for a in range(size) for b in range(size)] + [np.full(len(ys), 255.0)], 1)
    want = source[ys, xs].astype("f")
    weights = np.linalg.solve(rows.T @ rows + 30.0 * len(ys) * np.eye(size * size + 1) * 0.1, rows.T @ want)
    out = cv2.filter2D(print_.astype("f"), -1, weights[:-1].reshape(size, size).astype("f"),
                       delta=float(255 * weights[-1]), borderType=cv2.BORDER_REPLICATE)
    # Print is black or white almost everywhere. A linear filter alone leaves it grey.
    crisp = lambda image, gain: np.clip((image - 128) * gain + 128, 0, 255)
    best = None
    for gain in (1.0, 1.2, 1.45, 1.75):
        error = float(np.abs(crisp(out[ys, xs], gain) - want).mean())
        if best is None or error < best[1] + 0.4:
            best = gain, error
    out = cv2.addWeighted(out, best[0], out, 0, 128 - 128 * best[0], dtype=cv2.CV_8U)  # crisp(), rounded
    return out, best[1]


def plain_screen(guide):
    """Even screentone. Print from beside it keeps the dots in step, which a resampled page cannot."""
    level = cv2.GaussianBlur(guide.astype("f"), (0, 0), 3)
    mean = cv2.blur(level, (25, 25))
    spread = np.sqrt(np.maximum(0, cv2.blur(level * level, (25, 25)) - mean * mean))
    return (spread < 7) & (mean > 25) & (mean < 243)


def even_grey(image):
    """Places of one even grey. Print is made of dots, but digital volumes are often smoothed."""
    a = image.astype("f")
    mean = cv2.blur(a, (7, 7))
    spread = np.sqrt(np.maximum(0, cv2.blur(a * a, (7, 7)) - mean * mean))
    flat = ((mean > 40) & (mean < 238) & (spread < 9)).astype("uint8")
    return cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((5, 5), "uint8")) > 0


def smoothed(print_, valid, source):
    """Shading of an edition whose dots were smoothed to grey. Its lines are as good as any,
    but this would stand out among the dots of the source."""
    grey = even_grey(print_) & valid
    if grey.mean() < 0.005 or grey.mean() < 3 * even_grey(source).mean():
        return np.zeros(valid.shape, bool)
    return cv2.dilate(grey.astype("uint8"), np.ones((9, 9), "uint8")) > 0


def fill(source, guide, image, hole, letters, donors, worst=26.0, least=60, lines=None):
    """Put the drawing of other editions into the hole. Returns the image and what is filled.

    lines marks thin drawn lines. One edition has to show such a line as a whole.
    """
    clean = print_quilt.bare_art(source, guide, letters)
    ready = []
    for donor in donors:
        if donor is None:
            continue
        print_, valid = np.clip(donor[0], 0, 255).astype("uint8"), donor[1]
        bare = print_quilt.bare_art(print_, guide, letters) & valid
        shared = bare & clean
        if not (found := matched(print_, source, shared)) or found[1] > worst:
            continue
        # A page can fit as a whole and still be off in one corner.
        both = shared.astype("f")
        off = cv2.blur(np.abs(found[0].astype("f") - source) * both, (91, 91))
        off /= cv2.blur(both, (91, 91)) + 1e-3
        ready.append((found[1], found[0], bare & (off < 1.5 * worst)))
    out, filled = image.copy(), np.zeros(hole.shape, bool)
    wanted = hole & ~plain_screen(guide)
    if lines is not None:
        count, strokes, sizes, _ = cv2.connectedComponentsWithStats((lines & ~hole).astype("uint8"))
    for _, print_, bare in sorted(ready, key=lambda r: r[0]):
        # Crumbs of print between other fill would break up thin lines.
        part = wanted & bare & ~filled
        solid = cv2.morphologyEx(part.astype("uint8"), cv2.MORPH_OPEN, np.ones((9, 9), "uint8"))
        part &= cv2.dilate(solid, np.ones((5, 5), "uint8")) > 0
        if lines is not None:
            free = bare & ~filled
            whole = np.bincount(strokes[free], minlength=count) > 0.97 * sizes[:, 4]
            whole[0] = False
            part |= whole[strokes] & free
        n, labels, stats, _ = cv2.connectedComponentsWithStats(part.astype("uint8"))
        part &= (stats[:, 4] >= least)[labels]
        out[part] = print_[part]
        filled |= part
    return out, filled
