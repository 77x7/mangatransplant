"""Colour pages: the sharper picture of a foreign edition with the few words of the English page.

Both editions print the same painting. What differs are credits and requests, mostly on the frame. Those places
come from the English page, enlarged. A page with more differences than that is left alone.
"""
import cv2
import numpy as np

MOST = 0.5  # of the page may be words and their boxes. They are no worse than on the English page.


def laid(english, foreign):
    """How the English page lies on the foreign one, or None if that is another picture."""
    grey = lambda image: cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    scale = english.shape[0] / foreign.shape[0]
    small = cv2.resize(grey(foreign), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(4000)
    (a, d), (b, e) = sift.detectAndCompute(grey(english), None), sift.detectAndCompute(small, None)
    if min(len(a), len(b)) < 30:
        return None
    pairs = [m for m, n in cv2.BFMatcher().knnMatch(d, e, k=2) if m.distance < 0.72 * n.distance]
    if len(pairs) < 30:
        return None
    mat, valid = cv2.estimateAffine2D(np.float32([a[m.queryIdx].pt for m in pairs]),
                                      np.float32([b[m.trainIdx].pt for m in pairs]) / scale, ransacReprojThreshold=4)
    if mat is None or valid.sum() < max(30, 0.7 * len(pairs)) or max(abs(mat[0, 1]), abs(mat[1, 0])) > 0.02 or (
            np.ptp(mat.diagonal()) > 0.03 * mat[0, 0]):
        return None
    return mat


def onto(english, foreign, mat):
    """Both on the paper of the English page: (English enlarged, foreign, where the foreign page reaches)."""
    height, width = english.shape[:2]
    left, top = np.floor(mat @ (0, 0, 1)).astype(int)
    right, bottom = np.ceil(mat @ (width, height, 1)).astype(int)
    move = np.float64([[1, 0, -left], [0, 1, -top]])
    size = int(right - left), int(bottom - top)
    page = cv2.warpAffine(english, np.vstack([move, [0, 0, 1]])[:2] @ np.vstack([mat, [0, 0, 1]]), size,
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    reach = cv2.warpAffine(np.full(foreign.shape[:2], 255, "uint8"), move, size, flags=cv2.INTER_NEAREST) > 0
    return page, cv2.warpAffine(foreign, move, size, flags=cv2.INTER_NEAREST), reach


def like(english, foreign, same):
    """The English page in the colours of the foreign one, learnt around each place where they show the same."""
    weight = same.astype("f")
    share = cv2.blur(weight, (201, 201))[..., None] + 1e-3
    gap = (foreign.astype("f") - english) * weight[..., None]
    shift = cv2.GaussianBlur(cv2.blur(gap, (201, 201)) / share, (0, 0), 20)
    # Ink stays ink and paper stays paper.
    room = np.clip(np.minimum(english, 255 - english.astype("f")) / 50, 0, 1)
    return np.clip(english + np.clip(shift, -30, 30) * room, 0, 255)


def same_logo(english, foreign):
    """Whether both are white pages with nothing but the same mark on them."""
    marks = []
    for image in (english, foreign):
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        ink = grey < 128
        if not 0.001 < ink.mean() < 0.08 or (grey > 240).mean() < 0.85:
            return False
        ys, xs = np.nonzero(ink)
        height, width = grey.shape
        marks.append((cv2.resize(grey[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], (160, 80), interpolation=cv2.INTER_AREA),
                      np.array([xs.min() / width, ys.min() / height, xs.max() / width, ys.max() / height])))
    (a, at), (b, there) = marks
    return np.abs(at - there).max() < 0.2 and np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.95


def combined(english, foreign):
    """The foreign picture with the English words, cut like the English page. None where that is no gain or not safe."""
    if foreign.shape[0] < 1.1 * english.shape[0]:
        return None
    if same_logo(english, foreign):
        return foreign
    mat = laid(english, foreign)
    if mat is None or mat[0, 0] < 1.1:
        return None
    # The foreign page can be a spread of which English shows one half.
    page, foreign, there = onto(english, foreign, mat)
    if there.mean() < 0.85:
        return None
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 3)
    gap = np.abs(soft(page) - soft(foreign)).max(axis=2)
    gap[~there] = 0
    if np.median(gap[there]) > 18:
        return None
    apart = cv2.morphologyEx((gap > 32).astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    # The letters of a line belong together, with a little ground around them.
    apart = cv2.morphologyEx(apart, cv2.MORPH_CLOSE, np.ones((25, 45), "uint8"))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(apart)
    keep = stats[:, 4] > 250
    keep[0] = False
    apart = cv2.dilate(keep[labels].astype("uint8"), np.ones((17, 17), "uint8")) > 0
    apart &= cv2.dilate((gap > 12).astype("uint8"), np.ones((13, 13), "uint8")) > 0  # No painting between the words.
    if (apart & there).sum() > MOST * there.sum():
        return None
    words = like(page, foreign, there & ~apart & (gap < 24))
    apart |= cv2.erode(there.astype("uint8"), np.ones((9, 9), "uint8")) == 0
    share = np.maximum(cv2.GaussianBlur(apart.astype("f"), (0, 0), 3), ~there)[..., None]
    return np.rint(foreign * (1 - share) + words * share).astype("uint8")
