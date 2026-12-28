"""Measure what page_gate.py misses: plant known damage in good pages and count what it finds.

plant_damage.py ENGLISH SOURCE FIRST_PASS FINISHED WORK [--donor DIR] [--rounds N]

Every round copies the finished chapter to WORK, damages each lettered page in one way at a random place,
and judges it again. The report says per kind of damage how often the place was found, and how often the
page's score then reached the level from which it is mended.
"""

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "src"))
import final_check as check
import page_gate
import retype
import transplant


def text_boxes(page):
    return [[max(0, int(v)) for v in r["box"]] for r in page["retype"].get("records", []) if r.get("accepted")]


def letters(ours, box):
    """The separate letters of a line: rows of x, y, w, h, area and the image of their labels."""
    x, y, u, v = box
    here = (ours[y:v, x:u] < 128).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(here)
    keep = [k for k in range(1, n) if stats[k][0] > 0 and stats[k][1] > 0
            and stats[k][0] + stats[k][2] < u - x and stats[k][1] + stats[k][3] < v - y]
    return labels, stats, keep


def paper(ours, box):
    x, y, u, v = box
    return ours[y:v, x:u].size > 0 and np.median(ours[y:v, x:u]) > 235


def pick(rng, items):
    items = list(items)
    return items[rng.integers(len(items))] if items else None


def art_spot(rng, page, size, dark=(.12, .6)):
    """A random place with drawing which we changed: the only art the judge answers for."""
    ours, source = page["ours"], page["source"]
    changed = cv2.absdiff(ours, source) > 40
    near = cv2.dilate(changed.astype("uint8"), np.ones((15, 15), "uint8")) > 0
    for x, y, u, v in text_boxes(page):
        near[max(0, y - 6):v + 6, max(0, x - 6):u + 6] = False
    share = cv2.boxFilter((ours < 128).astype("f"), -1, (size, size))
    seen = cv2.boxFilter(near.astype("f"), -1, (size, size))
    ys, xs = np.nonzero((share > dark[0]) & (share < dark[1]) & (seen > .5))
    ok = (xs > size) & (ys > size) & (xs < ours.shape[1] - size) & (ys < ours.shape[0] - size)
    ys, xs = ys[ok], xs[ok]
    if not len(ys):
        return None
    i = rng.integers(len(ys))
    return [int(xs[i]) - size // 2, int(ys[i]) - size // 2, int(xs[i]) + size // 2, int(ys[i]) + size // 2]


# Each of these changes page["ours"] and returns the box of the damage, or None where the page has no place for it.
def lost_line(rng, page):
    box = pick(rng, (b for b in text_boxes(page) if paper(page["ours"], b)))
    if box:
        x, y, u, v = box
        page["ours"][y:v, x:u] = 255
    return box


def lost_letter(rng, page):
    ours = page["ours"]
    for _ in range(20):
        box = pick(rng, (b for b in text_boxes(page) if paper(ours, b)))
        if box is None:
            return None
        labels, stats, keep = letters(ours, box)
        big = [k for k in keep if stats[k][3] > .4 * (box[3] - box[1])]
        if len(big) < 4:
            continue
        k = pick(rng, big)
        x, y, w, h = (int(i) for i in stats[k][:4])
        ours[box[1]:box[3], box[0]:box[2]][cv2.dilate((labels == k).astype("uint8"), np.ones((5, 5))) > 0] = 255
        return [box[0] + x, box[1] + y, box[0] + x + w, box[1] + y + h]


def swapped_letter(rng, page):
    ours = page["ours"]
    for _ in range(20):
        box = pick(rng, (b for b in text_boxes(page) if paper(ours, b)))
        if box is None:
            return None
        labels, stats, keep = letters(ours, box)
        big = [k for k in keep if stats[k][3] > .4 * (box[3] - box[1])]
        if len(big) < 5:
            continue
        a, b = rng.choice(big, 2, replace=False)
        region = ours[box[1]:box[3], box[0]:box[2]]
        stamp = lambda k: region[stats[k][1]:stats[k][1] + stats[k][3], stats[k][0]:stats[k][0] + stats[k][2]].copy()
        one, two = stamp(a), stamp(b)
        if one.shape == two.shape or cv2.matchTemplate(cv2.resize(two, one.shape[::-1]), one, cv2.TM_CCOEFF_NORMED).max() > .6:
            continue
        x, y, w, h = (int(i) for i in stats[a][:4])
        region[cv2.dilate((labels == a).astype("uint8"), np.ones((5, 5))) > 0] = 255
        region[y:y + h, x:x + w] = np.minimum(region[y:y + h, x:x + w], cv2.resize(two, (w, h)))
        return [box[0] + x, box[1] + y, box[0] + x + w, box[1] + y + h]


def lost_dot(rng, page):
    ours, spots = page["ours"], []
    for box in text_boxes(page):
        if not paper(ours, box):
            continue
        labels, stats, keep = letters(ours, box)
        high = box[3] - box[1]
        spots += [(box, labels == k, stats[k]) for k in keep
                  if stats[k][4] >= 14 and max(stats[k][2:4]) < .3 * high]
    if (hit := pick(rng, spots)) is None:
        return None
    box, dot, s = hit
    ours[box[1]:box[3], box[0]:box[2]][cv2.dilate(dot.astype("uint8"), np.ones((5, 5))) > 0] = 255
    return [box[0] + int(s[0]), box[1] + int(s[1]), box[0] + int(s[0] + s[2]), box[1] + int(s[1] + s[3])]


def moved_line(rng, page):
    ours = page["ours"]
    box = pick(rng, (b for b in text_boxes(page) if paper(ours, b)))
    if box is None:
        return None
    x, y, u, v = box
    ours[y:v, x:u] = cv2.warpAffine(ours[y:v, x:u], np.float32([[1, 0, 7], [0, 1, 0]]), (u - x, v - y), borderValue=255)
    return box


def hole(rng, page):
    if (box := art_spot(rng, page, 34)) is not None:
        x, y, u, v = box
        cv2.ellipse(page["ours"], ((x + u) // 2, (y + v) // 2), (17, 12), int(rng.integers(180)), 0, 360, 255, -1)
    return box


def smear(rng, page):
    if (box := art_spot(rng, page, 60)) is not None:
        x, y, u, v = box
        page["ours"][y:v, x:u] = cv2.GaussianBlur(page["ours"][y:v, x:u], (0, 0), 4)
    return box


def slipped_art(rng, page):
    if (box := art_spot(rng, page, 60)) is not None:
        x, y, u, v = box
        page["ours"][y:v, x:u] = np.roll(page["ours"][y:v, x:u], 9, axis=1)
    return box


def flat_tone(rng, page):
    """Screentone which became a smooth grey."""
    ours = page["ours"]
    fine = check.detail(ours, 6)
    mean = cv2.blur(ours.astype("f"), (31, 31))
    changed = cv2.dilate((cv2.absdiff(ours, page["source"]) > 40).astype("uint8"), np.ones((15, 15), "uint8")) > 0
    good = (fine > 45) & (mean > 90) & (mean < 210)
    share = cv2.boxFilter((good & changed).astype("f"), -1, (60, 60))
    ys, xs = np.nonzero(share > .8)
    if not len(ys):
        return None
    i = rng.integers(len(ys))
    x, y = max(0, int(xs[i]) - 30), max(0, int(ys[i]) - 30)
    ours[y:y + 60, x:x + 60] = cv2.GaussianBlur(ours[y:y + 60, x:x + 60], (0, 0), 9)
    return [x, y, x + 60, y + 60]


def foreign_rest(rng, page):
    """A piece of the foreign lettering which was never removed."""
    ours, source = page["ours"], page["source"]
    rows = [r for r in page["source_read"] if r["h"] > 14 and r["w"] > 60]
    for _ in range(20):
        if (r := pick(rng, rows)) is None:
            return None
        x, y, w, h = (max(0, int(r[k])) for k in "xywh")
        w = min(w, max(60, 3 * h))
        if (cv2.absdiff(ours[y:y + h, x:x + w], source[y:y + h, x:x + w]) > 60).mean() > .1:
            ours[y:y + h, x:x + w] = source[y:y + h, x:x + w]
            return [x, y, x + w, y + h]


KINDS = [lost_line, lost_letter, swapped_letter, lost_dot, moved_line, hole, smear, slipped_art, flat_tone, foreign_rest]


def touches(f, box, reach=12):
    a, b, c, d = f["box"]
    if f["box"] == [0, 0, 9, 9]:
        return True
    x, y, u, v = box
    return min(c, u) - max(a, x) > -reach and min(d, v) - max(b, y) > -reach


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("english", "source", "base", "finished", "work"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--donor", type=Path, action="append", default=[])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--show", type=Path, help="write a picture of each damage nobody found to this folder")
    a = ap.parse_args()
    report = json.loads((a.base / "verification.json").read_text())["pages"]
    records = {r["page"]: r for r in json.loads((a.finished / "retype.json").read_text())}
    sources = transplant.list_pages(a.source)
    reads = transplant.EnglishWords(sources, scale=1).result()
    rng = np.random.default_rng(a.seed)
    before = page_gate.judge(a.english, a.source, a.base, a.finished, a.workers, donors=a.donor, mend=False)
    clean = {n: s for n, s in check.scores(before).items()}
    tally, misses = defaultdict(lambda: [0, 0, 0]), []
    for number in range(a.rounds):
        work = a.work / f"round-{number}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        for f in a.finished.iterdir():
            if f.is_file():
                shutil.copy2(f, work / f.name)
        planted = {}
        for k, p in enumerate(report):
            if not check.judgeable(p) or clean.get(k + 1, 0) >= check.BAD_PAGE:
                continue
            target = work / f"{p['first_output']:03}.png"
            page = dict(ours=cv2.imread(str(target), 0), source=cv2.imread(str(sources[p["source"]]), 0),
                        retype=records[k + 1], source_read=reads.get(sources[p["source"]], []))
            if page["ours"].shape != page["source"].shape:
                continue
            for i in range(len(KINDS)):  # The next kind which has a place on this page.
                kind = KINDS[(k + number * 3 + i) % len(KINDS)]
                if (box := kind(rng, page)) is not None:
                    cv2.imwrite(str(target), page["ours"])
                    planted[k + 1] = (kind.__name__, box, target)
                    break
        found = page_gate.judge(a.english, a.source, a.base, work, a.workers, donors=a.donor, mend=False)
        for n, (kind, box, target) in planted.items():
            hits = [f for f in found if f["page"] == n and check.blocking(f) and touches(f, box)
                    and not any(f["kind"] == o["kind"] and f["box"] == o["box"] for o in before)]
            tally[kind][0] += 1
            tally[kind][1] += bool(hits)
            tally[kind][2] += check.score(hits) >= check.BAD_PAGE
            if not hits:
                misses.append(dict(round=number, page=n, kind=kind, box=box))
                if a.show:
                    a.show.mkdir(parents=True, exist_ok=True)
                    x, y, u, v = box
                    crop = lambda f: cv2.imread(str(f), 0)[max(0, y - 60):v + 60, max(0, x - 80):u + 80]
                    cv2.imwrite(str(a.show / f"{kind}-r{number}-p{n}.png"),
                                np.hstack([crop(a.finished / target.name), crop(target)]))
    print(json.dumps(dict(clean_pages_with_a_fault=clean, found={k: dict(planted=v[0], found=v[1], mended=v[2])
                                                                 for k, v in sorted(tally.items())}, missed=misses), indent=1))
    total = np.sum(list(tally.values()), axis=0)
    print(f"{total[1]} of {total[0]} found, {total[2]} bad enough to be mended", file=sys.stderr)


if __name__ == "__main__":
    main()
