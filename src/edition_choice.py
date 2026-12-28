"""Decide from the pages alone which edition of a chapter to letter in English, or that none is worth it.

edition_choice.py ENGLISH fr=DIR th=DIR ...

A Japanese edition (ja=DIR) only lends the art which the others cover, such as that below redrawn effects.
"""

import argparse
import json
import sys

import cv2
import numpy as np

import transplant

HEIGHT = 2100  # All editions are compared at this height, so that enlarging a scan gains nothing.
SAMPLE = 8  # So many pages from the middle of the chapter are looked at.
WORTH = 2.0  # The best edition must hold this many times the fine detail of the English one.
LENDERS = {"ja"}  # Only their art is used: Japanese words look like the effects, which stay on the page.
CLOSE = .7  # Editions with this share of the best detail are told apart by how much art they cover.


def detail(gray):
    """Strength of the finest strokes against that of the coarse ones, for every part of a page with drawing."""
    if gray.shape[0] != HEIGHT:
        scale = HEIGHT / gray.shape[0]
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    n = 256
    freq = np.fft.fftfreq(n)
    radius = np.hypot(*np.meshgrid(freq, freq))
    fine, coarse = (radius >= .28) & (radius < .42), (radius > .03) & (radius < .12)
    window = np.outer(np.hanning(n), np.hanning(n))
    values = []
    for y in range(n // 2, gray.shape[0] - n, n):
        for x in range(n // 4, gray.shape[1] - n, n):
            tile = gray[y:y + n, x:x + n].astype(float)
            if tile.std() < 40:
                continue
            power = abs(np.fft.fft2((tile - tile.mean()) * window)) ** 2
            values.append(power[fine].mean() / power[coarse].mean())
    return values


def covered(own, others):
    """Share of the page where this edition hides art which the others agree on.

    Text on plain paper hides nothing, so only places which are not blank in the others count.
    others are pairs of a page laid on this one and the mask of where it is valid.
    """
    if len(others) < 2:
        return None
    soft = lambda a: cv2.GaussianBlur(a, (0, 0), 5).astype("f")
    stack = np.stack([soft(o) for o, _ in others])
    valid = np.all([v for _, v in others], axis=0)
    if valid.mean() < .5:
        return None
    middle = np.median(stack, axis=0)
    agree = (abs(stack - middle) < 18).sum(0) >= max(2, len(others) // 2 + 1)
    art = (middle < 235) & agree & valid
    return float((art & (abs(soft(own) - middle) > 45)).sum() / valid.sum())


def middle_pages(paths, count=SAMPLE):
    start = max(0, (len(paths) - count) // 2)
    return range(start, min(len(paths), start + count))


def gray(path):
    return cv2.cvtColor(transplant.read(path), cv2.COLOR_BGR2GRAY)


def measure(english, editions):
    """The detail of English and of each edition, and how much art each edition covers."""
    folders = {"en": english, **editions}
    pages = {k: transplant.list_pages(d) for k, d in folders.items()}
    if missing := [k for k, p in pages.items() if not p]:
        raise ValueError(f"no pages for {', '.join(missing)}")
    table = {}
    for key, paths in pages.items():
        seen, heights = [], []
        for i in middle_pages(paths):
            page = gray(paths[i])
            heights.append(page.shape[0])
            seen += detail(page)
        table[key] = dict(pages=len(paths), height=int(np.median(heights)),
                          detail=float(np.median(seen)) if seen else 0.0, covered=None)
    # Laying the editions on each other is slow, so only those are compared which could be chosen.
    for key in rivals(table):
        rest = [k for k in folders if k != key and k not in LENDERS]
        donors = transplant.Donors([folders[k] for k in rest])
        donors.measured = True  # Every edition has a say here, soft ones too.
        shares = []
        for i in list(middle_pages(pages[key]))[1:-1:2]:
            own = gray(pages[key][i])
            share = covered(own, [d for d in donors.for_page(own, i) if d is not None])
            if share is not None:
                shares.append(share)
        table[key]["covered"] = float(np.mean(shares)) if shares else None
    return table


def rivals(table):
    """The editions between which only their covered art decides."""
    others = {k: v["detail"] for k, v in table.items() if k != "en" and k not in LENDERS}
    best = max(others.values(), default=0)
    if best < WORTH * table["en"]["detail"]:
        return []
    close = [k for k, v in others.items() if v >= CLOSE * best]
    return close if len(close) > 1 else []


def choose(table):
    """The edition to letter and the ones to borrow art from, or the reason why English should stay."""
    english = table["en"]["detail"]
    lenders = [k for k in table if k in LENDERS]
    others = {k: v for k, v in table.items() if k != "en" and k not in LENDERS}
    if not others:
        return dict(source=None, donors=[], reason="no other edition")
    best = max(v["detail"] for v in others.values())
    gain = best / max(english, 1e-9)
    if gain < WORTH:
        return dict(source=None, donors=[], gain=round(gain, 2), reason="the English edition is as sharp already")
    close = rivals(table) or [max(others, key=lambda k: others[k]["detail"])]
    hidden = lambda k: 1.0 if others[k]["covered"] is None else others[k]["covered"]
    source = min(close, key=lambda k: (hidden(k), -others[k]["detail"]))
    donors = sorted((k for k in others if k != source), key=lambda k: -others[k]["detail"])
    donors += lenders
    return dict(source=source, donors=donors, gain=round(others[source]["detail"] / max(english, 1e-9), 2),
                reason="")


def parse(items):
    """{'fr': folder} from 'fr=folder'."""
    result = {}
    for item in items:
        key, _, folder = item.partition("=")
        if not folder or key == "en" or key in result:
            raise ValueError(f"expected LANGUAGE=FOLDER once for each edition, not {item}")
        result[key] = folder
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("english")
    ap.add_argument("editions", nargs="+", metavar="LANGUAGE=FOLDER")
    a = ap.parse_args(argv)
    table = measure(a.english, parse(a.editions))
    result = choose(table)
    print(json.dumps(dict(result, editions=table), indent=2))
    return 0 if result["source"] else 3


if __name__ == "__main__":
    sys.exit(main())
