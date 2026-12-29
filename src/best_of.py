"""Keep what an earlier version of a finished page did better, spot by spot.

best_of.py ENGLISH SOURCE BASE FINISHED EARLIER

BASE is the folder of the first pass, FINISHED that of the new pages and EARLIER one with the pages shown so far, by the
same numbers. A new program improves most places, but never all of them. Outside the spots both versions are the same,
so either one can be taken there without a seam. FINISHED is changed in place, and best_of.json says where.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

import retype
import transplant
import visual_qa as qa

APART = 48  # Greys which differ by less look the same.
REACH = 31  # Differences this close to each other are one spot, so that no word is made of both versions.
GAIN, SHARE = 25, 0.15  # Lettering on paper: so much lower must the cost of the earlier version be. The new one wins a tie.
SURE = 0.93  # In a drawing one version must cost less than this share of the other to be the better one.
CLOSE, CRISP = 0.87, 0.025  # Closer than this, the one with so much less grey is the sharper print and wins.
# Between equals the one without a single bad point wins, such as a trace of a letter, and else the earlier one.


def soft(image, sigma):
    return cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)


def greys(image):
    """The share of middle greys around each pixel. Print has few, scans and smears are full of them."""
    return cv2.blur(((image > 45) & (image < 210)).astype("f"), (9, 9))


def spots(old, new, ref, source, seen, kept=(), covered=None):
    """[(box, mask, cost of old, cost of new, whether it is on plain paper, their worst points, their greys)] of every place where the two versions differ.

    English tells what has to be there, and the foreign print how it is drawn wherever no words cover it.
    kept are boxes in which the foreign effect stays, so that the print is right and English is not.
    covered marks foreign words. Beyond the English scan the print is the only witness, except under them.
    """
    judge = seen if covered is None else seen | ~covered
    apart = cv2.morphologyEx((cv2.absdiff(old, new) > APART).astype("uint8"), cv2.MORPH_OPEN, np.ones((2, 2), "uint8"))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(apart, np.ones((REACH, REACH), "uint8")))
    if n < 2:
        return []
    want, print_ = soft(ref, 1.6), soft(source, 1.6)
    free = np.abs(soft(source, 3) - soft(ref, 3)) < 22
    for x, y, u, v in kept:
        place = np.s_[max(0, y - 12) : v + 12, max(0, x - 12) : u + 12]
        free[place], want[place] = True, print_[place]
    beyond = judge & ~seen
    free[beyond], want[beyond] = True, print_[beyond]
    near = cv2.dilate(apart, np.ones((9, 9), "uint8")) > 0  # What both show alike says nothing about either.
    costs, grey = [], [greys(image) for image in (old, new)]
    for image, mid in zip((old, new), grey):
        look = soft(image, 1.6)
        cost = np.maximum(0, np.abs(look - want) - 16) * np.where(free, 0.5, 1)
        costs.append(cost + np.abs(look - print_) * free * 0.6 + np.maximum(0, mid - 0.42) * 90)
    found = []
    for k in range(1, n):
        x, y, w, h = (int(c) for c in stats[k][:4])
        place = np.s_[y : y + h, x : x + w]
        inside = labels[place] == k
        judged = inside & judge[place] & near[place]
        # Under foreign words beyond the English scan nobody can tell.
        if apart[place][inside].sum() < 40 or judged.sum() < 0.7 * (inside & near[place]).sum():
            continue
        # The worst point of each, compared with the other one there.
        gap = cv2.blur((costs[0] - costs[1])[max(0, y - 9) : y + h + 9, max(0, x - 9) : x + w + 9], (15, 15))
        worst = float(gap.max()), float(-gap.min())
        blur = [float(mid[place][judged].mean()) for mid in grey]
        paper = float((np.where(seen, ref, source)[place][inside] > 235).mean()) > 0.55
        found.append(((x, y, x + w, y + h), inside, *(float(c[place][judged].sum()) / 255 for c in costs), paper, worst, blur))
    return found


def joined(old, new, found):
    """The new page with the spots which the old one shows better, and what was taken."""
    out, taken = new.copy(), []
    for (x, y, u, v), inside, before, after, paper, worst, blur in found:
        if CLOSE * before <= after <= before / CLOSE and abs(blur[0] - blur[1]) > CRISP:
            keep = blur[0] < blur[1]
        elif paper:
            keep = before + GAIN < after and before < (1 - SHARE) * after
        elif SURE * before <= after <= before / SURE:
            keep = worst[0] < 1.3 * worst[1]
        else:
            keep = before < after
        if keep:
            out[y:v, x:u][inside] = old[y:v, x:u][inside]
            taken.append(dict(box=[x, y, u, v], old=round(before), new=round(after)))
    return out, taken


def page(job):
    cv2.setNumThreads(1)
    new, old = (cv2.imread(str(job[k]), cv2.IMREAD_GRAYSCALE) for k in ("new", "old"))
    base, source = (cv2.imread(str(job[k]), cv2.IMREAD_GRAYSCALE) for k in ("base", "source"))
    if any(i is None or i.shape != new.shape for i in (old, base, source)):
        return []
    scans = [(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), rows) for f, rows in job["english"]]
    guide = np.hstack([i for i, _ in scans])
    ref, warp, agreement = retype.register(base, guide)
    if ref is None or agreement < 0.8:
        return []
    height, width = new.shape
    seen = cv2.warpAffine(np.full(guide.shape, 255, "uint8"), warp, (width, height),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    seen = cv2.erode(seen.astype("uint8"), np.ones((13, 13), "uint8"), borderValue=0) > 0
    lines, offset = [], 0
    for scan, rows in scans:
        rows = [dict(r, x=r["x"] + offset) for r in rows]
        offset += scan.shape[1]
        for row, rect in zip(rows, transplant.word_boxes_small(rows, warp)):
            if item := qa.line_box(rect, 1.0, new.shape):
                lines.append((row["text"], *item))
    boxes = [(text, [int(c) for c in box]) for text, box, *_ in lines]
    kept = [b for _, b in retype.effect_labels(boxes, job["report"].get("suppressed_labels"))]
    kept += [[int(e["x"]), int(e["y"]), int(e["x"] + e["w"]), int(e["y"] + e["h"])]
             for e in job["report"].get("retained_effects") or ()]
    # English shows its closing strip in this corner and the print often closing words of its own, so that
    # neither tells what belongs there. The new version has taken both away.
    corner = retype.closing_corner(new.shape, lines)
    guide_ = np.clip(ref, 0, 255).astype("uint8")
    out, taken = joined(np.where(corner, new, old), new, spots(
        np.where(corner, new, old), new, guide_, source, seen, kept,
        retype.near_words(new.shape, job["read"], wide=True) if job.get("read") is not None else None))
    if taken:
        cv2.imwrite(str(job["new"]), out, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return taken


def improve(english, source, base, finished, earlier, workers=3):
    """Do it for a chapter. Returns {page number from 1: what was taken from the earlier version}."""
    english, source = transplant.list_pages(english), transplant.list_pages(source)
    report = json.loads((Path(base) / "verification.json").read_text())["pages"]
    words = transplant.EnglishWords(english)
    foreign = transplant.foreign_words(source)[0] or {}
    words = words.result() or {}
    jobs = {}
    for p in report:
        name = f"{p['first_output']:03}.png"
        if type(p.get("source")) is int and (Path(earlier) / name).is_file():
            jobs[p["first_output"] + 1] = dict(
                new=Path(finished) / name, old=Path(earlier) / name, base=Path(base) / name, source=source[p["source"]],
                english=[(english[i], words.get(english[i], [])) for i in reversed(p["english"])], report=p,
                read=foreign.get(source[p["source"]], []))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return {n: taken for n, taken in zip(jobs, pool.map(page, jobs.values())) if taken}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("english", "source", "base", "finished", "earlier"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    taken = improve(a.english, a.source, a.base, a.finished, a.earlier, a.workers)
    (a.finished / "best_of.json").write_text(json.dumps(taken, indent=1))
    print("kept from before:", {n: len(t) for n, t in taken.items()} or "nothing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
