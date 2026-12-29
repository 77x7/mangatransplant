"""Check each transcript with an unrelated OCR engine before it can be typeset.

Google Lens supplies the words and later re-reads the page, so it repeats its own
mistakes. Tesseract is weaker on comic lettering but fails differently. Its silence
or noise proves nothing. Only a stable, sensible, different reading is a dispute.
"""

import difflib
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


def tesseract(images):
    """The text of each image. One call for all of them, since starting takes longer than reading."""
    with tempfile.TemporaryDirectory(prefix="lines-") as folder:
        names = []
        for i, image in enumerate(images):
            names.append(str(Path(folder) / f"{i}.png"))
            cv2.imwrite(names[-1], image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        listed = Path(folder) / "all.txt"
        listed.write_text("".join(n + "\n" for n in names))
        result = subprocess.run(
            ["tesseract", str(listed), "stdout", "--psm", "7", "-l", "eng"],
            capture_output=True, timeout=300 + 20 * len(images), check=True,
            env={"OMP_THREAD_LIMIT": "1", "PATH": "/usr/local/bin:/usr/bin:/bin"},
        )
    reads = result.stdout.decode("utf8", "replace").split("\f")
    if len(reads) == len(images) + 1 and not reads[-1].strip():
        reads.pop()  # Every text ends with the sign, or it only stands between them.
    if len(reads) != len(images):
        raise RuntimeError(f"tesseract read {len(reads)} of {len(images)} lines")
    return [" ".join(text.split()) for text in reads]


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
    # A soft G loses its bar and reads as O. No reader sees a bar which is not there.
    if known and len(got) == len(want) and all(a == b or (a, b) == ("G", "O") for a, b in zip(want, got)):
        return "unread"
    # A clipped read or a word from the next line is not a competing transcript.
    if not sensible or similar < 0.6 or got in want or want in got and len(got) - len(want) > 2:
        return "unread"
    return "disputed"


def hidden_question(guide, text, poly, height):
    """A question mark read as a letter leaves its dot below the hook."""
    if text[-1:] not in "Z27S":
        return False
    mask = np.zeros_like(guide)
    cv2.fillConvexPoly(mask, np.asarray(poly, "int32"), 1)
    mask = cv2.dilate(mask, np.ones((5, 5), "uint8"))
    n, labels, stats, centers = cv2.connectedComponentsWithStats((guide < 140).astype("uint8"))
    inside = np.bincount(labels[mask > 0], minlength=n) > 0.7 * stats[:, 4]
    tall = [k for k in range(1, n) if inside[k] and 0.4 * height < stats[k, 3] < 1.4 * height]
    if len(tall) < 2:
        return False
    last = max(tall, key=lambda k: stats[k, 0] + stats[k, 2])
    x, y, w, h = stats[last][:4]
    base = np.median([stats[k, 1] + stats[k, 3] for k in tall if k != last])
    return any(
        3 <= stats[k, 4] and max(stats[k, 2:4]) < 0.35 * height
        and x - 0.1 * w < centers[k][0] < x + w and y + h <= stats[k, 1] + 1
        and abs(stats[k, 1] + stats[k, 3] - base) < 0.2 * height and y + h < base - 0.05 * height
        for k in range(1, n) if k != last
    )


def check(guide, lines, workers=4):
    """Return {(text, *box): (verdict, read)} for lines which might be typeset."""
    if not available():
        return {}
    jobs = {}
    for text, box, poly, height in lines:
        if sum(c.isalpha() for c in text) >= 3 and 9 <= height <= 95:
            jobs[(text, *box)] = poly

    found, crops = {}, {}
    for key, poly in jobs.items():
        x, y, u, v = key[1:]
        height = np.ptp(np.asarray(poly)[:, 1])
        if hidden_question(guide[y:v, x:u], key[0], poly, height):
            found[key] = "disputed", key[0][:-1] + "?"
        else:
            crops[key] = [crop(guide[y:v, x:u], poly, s) for s in (3, 2)]
    images = [image for pair in crops.values() for image in pair]
    part = -(-len(images) // workers) or 1
    with ThreadPoolExecutor(workers) as pool:
        reads = [t for texts in pool.map(tesseract, [images[i : i + part] for i in range(0, len(images), part)])
                 for t in texts]
    for i, key in enumerate(crops):
        pair = reads[2 * i : 2 * i + 2]
        found[key] = judge(key[0], pair), pair[0]
    return {key: found[key] for key in jobs}
