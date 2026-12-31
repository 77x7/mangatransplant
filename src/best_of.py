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

import native
import retype
import screen_run
import transplant
import visual_qa as qa

APART = 48  # Greys which differ by less look the same,
FAINT = 20  # unless many together make a line soft.
LINE = 12  # Pixels. A difference this long is seen, however thin it is.
REACH = 31  # Differences this close to each other are one spot, so that no word is made of both versions.
SOFTER = (1.6, 2.0, 2.4)
SOFTNESS = 0.25
GAIN, SHARE = 25, 0.15  # Lettering on paper: so much lower must the cost of the earlier version be. The new one wins a tie.
VISIBLE = 6  # Greys. A worst point below this is none.
CLEAR = 0.4, 60  # A distance from the scan under this share of the other one, and by so many black pixels, decides alone.
SURE = 0.93  # In a drawing one version must cost less than this share of the other to be the better one.
CLOSE, EVEN, CRISP = 0.87, 12, 0.004  # Closer than this, as a share or in black pixels, the one with so much harder edges is the sharper print and wins.
# Between equals the one without a single bad point wins, such as a trace of a letter, and else the earlier one.


def soft(image, sigma):
    return cv2.GaussianBlur(image.astype("f"), (0, 0), sigma)


def greys(image):
    """The share of middle greys around each pixel. Print has few, scans and smears are full of them."""
    return cv2.blur(((image > 45) & (image < 210)).astype("f"), (9, 9))


def edges(image):
    """How hard the edges around each pixel are. Unlike the greys it does not take small dots for a smear."""
    return cv2.blur(np.abs(image.astype("f") - soft(image, 1)), (9, 9))


def as_printed(want, ref, source, free):
    """The scan with its greys as light as the print has them around each place. Editions differ in that by a good deal."""
    tones = retype.print_tones(np.clip(ref, 0, 255).astype("uint8"), source, free)
    ref_s25 = soft(ref, 2.5)
    aim = native.interp_256(ref_s25, tones)
    offset, _ = screen_run.own_tone(source, aim, np.zeros(source.shape, bool))
    # Only screens. Black and paper are the same in all of them, and so is everything at an edge.
    grey = (aim > 30) & (aim < 235) & screen_run.even(ref)
    level = np.clip(ref_s25, 0, 255)
    seen = np.histogram(level[free], 256, (0, 256))[0]
    known = np.convolve(seen, np.ones(13), "same") > 400  # Of other greys the page tells nothing.
    grey &= known[level.astype("uint8")]
    change = np.where(grey, np.clip(aim - ref_s25 + offset, -45, 45), 0)
    return want + soft(change, 2)


def usual(value, free):
    """What a measure of the print is around each place, from where it shows the same art as English."""
    weight = free.astype("f")
    share = cv2.blur(weight, (121, 121))
    return np.where(share > 0.05, cv2.blur(value * weight, (121, 121)) / (share + 1e-4), np.nan)


def spots(old, new, ref, source, seen, kept=(), covered=None):
    """[(box, mask, cost of old, cost of new, whether it is on plain paper, their worst points, how soft they are,
    which one (1 or 2) alone fits the scan, or False)] of every place where the two versions differ.

    English tells what has to be there, and the foreign print how it is drawn wherever no words cover it.
    kept are boxes in which the foreign effect stays, so that the print is right and English is not.
    covered marks foreign words. Beyond the English scan the print is the only witness, except under them.
    """
    judge = seen if covered is None else seen | ~covered
    apart = cv2.morphologyEx((cv2.absdiff(old, new) > APART).astype("uint8"), cv2.MORPH_OPEN, np.ones((2, 2), "uint8"))
    # A line one pixel wide is still a line. Dots which moved differ in short pieces only.
    count, parts, sizes, _ = cv2.connectedComponentsWithStats((cv2.absdiff(old, new) > 110).astype("uint8"))
    fine = (np.maximum(sizes[:, 2], sizes[:, 3]) >= LINE) & (sizes[:, 4] >= LINE)
    fine[0] = False
    fine = fine[parts]
    apart |= fine.astype("uint8")
    # The same letters, soft in one and sharp in the other, differ only a little and only along their edges.
    grey = [greys(image) for image in (old, new)]
    softer = (cv2.absdiff(old, new) > FAINT) & (np.abs(grey[0] - grey[1]) > 0.12)
    apart |= (softer & (cv2.blur(softer.astype("f"), (15, 15)) > 0.12)).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(apart, np.ones((REACH, REACH), "uint8")))
    if n < 2:
        return []
    want, print_ = soft(ref, 1.6), soft(source, 1.6)
    free = np.abs(soft(source, 3) - soft(ref, 3)) < 22
    want = as_printed(want, ref, source, free & judge)
    for x, y, u, v in kept:
        place = np.s_[max(0, y - 12) : v + 12, max(0, x - 12) : u + 12]
        free[place], want[place] = True, print_[place]
    beyond = judge & ~seen
    free[beyond], want[beyond] = True, print_[beyond]
    near = cv2.dilate(apart, np.ones((9, 9), "uint8")) > 0  # What both show alike says nothing about either.
    # Beside words of another language their edges reach into what else is the same.
    print_counts = free & (cv2.dilate((~free).astype("uint8"), np.ones((13, 13), "uint8")) == 0)
    # The scan is soft itself, so sharp print has to be softened as much before it can be compared with it.
    looks = [[soft(image, sigma) for sigma in SOFTER] for image in (old, new)]
    # Nobody sees that a letter stands a pixel beside its place, but everybody sees a soft one.
    square = np.ones((3, 3), "uint8")
    most, least = cv2.dilate(want, square), cv2.erode(want, square)
    # A soft copy of the scan is always closest to it. Where both show the same, being softer or a smear has its
    # price. Where they do not, the scan decides, because shaded lettering is grey and right.
    same = np.abs(soft(old, 2.5) - soft(new, 2.5)) < 24
    hard = [edges(image) for image in (old, new)]
    # In a screen, sharper than the print around is no better, and as grey as that is no smear.
    crisp = usual(edges(source), free & judge)
    dotted = usual((greys(source) > 0.15).astype("f"), free & judge) > 0.6
    crisp = np.where(dotted, crisp, 255)
    softness = [np.maximum(0, np.minimum(other, np.maximum(crisp, own)) - own) * same * SOFTNESS for own, other in (hard, hard[::-1])]
    smear = np.fmax(0.42, usual(greys(source), free & judge) + 0.12)
    fits = [[np.maximum(0, np.maximum(look - most, least - look) - 8) * np.where(free, 0.5, 1) for look in image] for image in looks]
    # The wavy edge of an old fill is too thin to count in a softened picture.
    false = [qa.false_lines(image, ref, source) * 255.0 for image in (old, new)]
    trials = [[fit + np.abs(image[0] - print_) * print_counts * 0.6 + np.maximum(0, mid - smear) * 90 * same + price + wrong for fit in own]
              for own, image, mid, price, wrong in zip(fits, looks, grey, softness, false)]
    found = []
    for k in range(1, n):
        x, y, w, h = (int(c) for c in stats[k][:4])
        place = np.s_[y : y + h, x : x + w]
        inside = labels[place] == k
        judged = inside & judge[place] & near[place]
        # Under foreign words beyond the English scan nobody can tell.
        if apart[place][inside].sum() < 40 and not fine[place][inside].any() or judged.sum() < 0.7 * (inside & near[place]).sum():
            continue
        costs = [min(t, key=lambda c: float(c[place][judged].sum())) for t in trials]
        # What fits the scan far better is right, however grey or soft it is. A smear and sharp print both fit.
        fit = [min(float(f[place][judged].sum()) for f in own) / 255 for own in fits]
        right = min(fit) < CLEAR[0] * max(fit) and max(fit) - min(fit) > CLEAR[1] and 1 + int(fit[1] < fit[0])
        # The worst point of each, compared with the other one there.
        gap = cv2.blur((costs[0] - costs[1])[max(0, y - 9) : y + h + 9, max(0, x - 9) : x + w + 9], (15, 15))
        worst = float(gap.max()), float(-gap.min())
        paper = float((np.where(seen, ref, source)[place][inside] > 235).mean()) > 0.55
        blur = [-float(edge[place][judged].mean()) / 255 for edge in hard]
        # Bolder strokes have more hard edge as well. That makes them bolder and not sharper.
        # A smear also changes the ink, but there the softer one has more.
        ink = [float(image[place][judged].mean()) / 255 for image in (old, new)]
        thin = max(1e-3, min(*ink, 1 - max(ink)))
        hardest = blur.index(min(blur))
        if paper and (ink[1 - hardest] - ink[hardest]) / thin >= abs(blur[0] - blur[1]) / max(1e-3, -max(blur)):
            blur = [min(blur)] * 2
        found.append(((x, y, x + w, y + h), inside, *(float(c[place][judged].sum()) / 255 for c in costs), paper, worst, blur, right))
    return found


def joined(old, new, found):
    """The new page with the spots which the old one shows better, and what was taken."""
    out, taken = new.copy(), []
    for (x, y, u, v), inside, before, after, paper, worst, blur, right in found:
        close = CLOSE * before <= after <= before / CLOSE or abs(before - after) < EVEN
        if right:
            keep = right == 1
        elif close and abs(blur[0] - blur[1]) > CRISP:
            keep = blur[0] < blur[1]
        elif paper:
            keep = before + GAIN < after and before < (1 - SHARE) * after
        elif SURE * before <= after <= before / SURE or abs(before - after) < EVEN / 2:
            keep = worst[0] <= max(1.3 * worst[1], VISIBLE)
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
    # The new version has the glow round a title from the scan itself. In the old one it can be hard or striped.
    glow = qa.grow(retype.title_glow(guide_, [line[1] for line in lines if line[3] > 50]), 10)
    # An earlier version has crumbs along the outlines of its letters, which must not come back with a spot.
    old = np.where(seen & ~corner, retype.clean_outlines(
        old, guide_, source, lines, np.zeros(new.shape, bool), (cv2.absdiff(old, source) < 24) & (old < 250)), old)
    old = np.where(glow, new, old)
    if job.get("read") is not None:
        old = np.where(retype.foreign_dots(old, source, guide_, job["read"], seen), 255, old).astype(old.dtype)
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
