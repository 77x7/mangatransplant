"""Check each transcript with an unrelated OCR engine before it can be typeset.

Google Lens supplies the words and later re-reads the page, so it repeats its own
mistakes. Tesseract is weaker on comic lettering but fails differently. Its silence
or noise proves nothing. Only a stable, sensible, different reading is a dispute.
"""

import difflib
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def available():
    return shutil.which("tesseract") is not None


def plain(text):
    return re.sub("[^A-Z0-9]", "", text.upper())


def crop(guide, poly, scale):
    """The line alone on white paper. Neighbouring lines and art are masked."""
    mask = np.zeros_like(guide)
    cv2.fillConvexPoly(mask, np.asarray(poly, "int32"), 1)
    mask = cv2.dilate(mask, np.ones((5, 5), "uint8"))
    x, y, w, h = cv2.boundingRect(mask)
    a = np.where(mask > 0, guide, 255).astype("uint8")[y : y + h, x : x + w]
    a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(a, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)


def tesseract(image):
    data = cv2.imencode(".png", image)[1].tobytes()
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "7", "-l", "eng"],
        input=data, capture_output=True, timeout=30, check=True,
        env={"OMP_THREAD_LIMIT": "1", "PATH": "/usr/local/bin:/usr/bin:/bin"},
    )
    return " ".join(result.stdout.decode("utf8", "replace").split())


def judge(text, reads):
    """Compare a transcript with two reads of the same print at different scales."""
    from block_type import vocabulary

    want = plain(text)
    if any(plain(r) == want for r in reads):
        return "agreed"
    if len({plain(r) for r in reads}) != 1:
        return "unread"
    words = re.findall(r"[A-Za-z0-9']+", reads[0])
    got = plain(reads[0])
    sensible = all(w.lower() in vocabulary() for w in words) and len(got) >= 4
    similar = difflib.SequenceMatcher(None, want, got, autojunk=False).ratio()
    # Inventing punctuation is a sign of a noisy read, not of a better one.
    marks = [set(re.findall(r"[^\w\s]", t.replace("’", "'"))) for t in (text, reads[0])]
    known = all(w.lower() in vocabulary() for w in re.findall(r"[A-Za-z]+", text))
    if known and marks[1] - marks[0]:
        return "unread"
    # A clipped read or a word from the next line is not a competing transcript.
    if not sensible or similar < 0.6 or got in want or want in got and len(got) - len(want) > 2:
        return "unread"
    return "disputed"


def check(guide, lines, workers=4):
    """Return {(text, *box): (verdict, read)} for lines which might be typeset."""
    if not available():
        return {}
    jobs = {}
    for text, box, poly, height in lines:
        if sum(c.isalpha() for c in text) >= 3 and 9 <= height <= 95:
            jobs[(text, *box)] = poly

    def one(item):
        key, poly = item
        x, y, u, v = key[1:]
        reads = [tesseract(crop(guide[y:v, x:u], poly, s)) for s in (3, 2)]
        return key, (judge(key[0], reads), reads[0])

    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one, jobs.items()))
