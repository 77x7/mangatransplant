"""OpenCV ends the whole process when it is asked for the connected parts of an empty image. Import this to get none instead."""
import functools

import cv2
import numpy as np


def _guarded(function, empty):
    if hasattr(function, "__wrapped__"):
        return function

    @functools.wraps(function)
    def call(image, *args, **options):
        if isinstance(image, np.ndarray) and image.size == 0:
            return empty(image)
        return function(image, *args, **options)
    return call


cv2.connectedComponents = _guarded(cv2.connectedComponents, lambda i: (1, np.zeros(i.shape[:2], np.int32)))
cv2.connectedComponentsWithStats = _guarded(cv2.connectedComponentsWithStats, lambda i: (
    1, np.zeros(i.shape[:2], np.int32), np.zeros((1, 5), np.int32), np.zeros((1, 2))))
