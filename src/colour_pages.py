"""Colour pages: the sharper picture of a foreign edition with the few words of the English page.

Both editions print the same painting. What differs are credits and requests, mostly on the frame. Those places
come from the English page, enlarged. A page with more differences than that is left alone.
"""
import cv2
import numpy as np

MOST = 0.12  # of the page may differ


def laid(english, foreign):
    """The English page enlarged onto the foreign one and where it reaches, or None if it is another picture."""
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
    height, width = foreign.shape[:2]
    there = cv2.warpAffine(np.full(english.shape[:2], 255, "uint8"), mat, (width, height), flags=cv2.INTER_NEAREST) > 0
    return cv2.warpAffine(english, mat, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), there


def like(english, foreign, same):
    """The English page in the colours of the foreign one, learnt around each place where they show the same."""
    weight = same.astype("f")
    share = cv2.blur(weight, (201, 201))[..., None] + 1e-3
    gap = (foreign.astype("f") - english) * weight[..., None]
    shift = cv2.GaussianBlur(cv2.blur(gap, (201, 201)) / share, (0, 0), 20)
    return np.clip(english + np.clip(shift, -30, 30), 0, 255)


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
    """The foreign picture with the English words, cut to what English shows. None where that is no gain or not safe."""
    if foreign.shape[0] < 1.1 * english.shape[0] or (foreign.shape[0] > foreign.shape[1]) != (english.shape[0] > english.shape[1]):
        return None
    if same_logo(english, foreign):
        return foreign
    if (got := laid(english, foreign)) is None:
        return None
    page, there = got
    if there.mean() < 0.85:
        return None
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 3)
    gap = np.abs(soft(page) - soft(foreign)).max(axis=2)
    gap[~there] = 0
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
    share = cv2.GaussianBlur(apart.astype("f"), (0, 0), 3)[..., None]
    out = np.rint(foreign * (1 - share) + words * share).astype("uint8")
    ys, xs = np.nonzero(there.all(axis=1) | (there.mean(axis=1) > 0.5))[0], np.nonzero(there.mean(axis=0) > 0.5)[0]
    return out[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
