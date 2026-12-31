"""Judge a finished chapter without anyone looking at it.

Compares every finished page with the English page and with the foreign page it was printed
from. Prints and returns the findings, and a score for each page with one that
final_check.blocking() accepts: 0 is flawless, 100 unusable.
"""

import argparse
import functools
import gc
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

import block_type
import closing
import english_print
import final_check as check
import letter_check
import mending
import mixed_art
import retype
import title_logo
import transplant
import visual_qa as qa


def untouched(ours, source, box):
    x, y, u, v = (max(0, int(c)) for c in box)
    here = cv2.absdiff(ours[y:v, x:u], source[y:v, x:u])
    return bool(here.size) and float((here > 40).mean()) < 0.02


def kept_effect(finding, ours, source, page, english, known, placed=()):
    """A sound effect which the first pass left in the foreign edition's own redraw on purpose.

    Dialogue nobody translated equals the foreign page just as well. So an effect is at most two
    words, and the first pass named it or it is lettered larger than dialogue.
    placed are the boxes of such names which the first pass did letter in English.
    """
    x, y, u, v = finding["box"]
    if finding["kind"] != "foreign text" and any(
            min(u, c) > max(x, a) and min(v, d) > max(y, b) for a, b, c, d in placed):
        return False
    suppressed = page.get("suppressed_labels") or []
    if finding["kind"] == "foreign text":
        text = finding["text"]
        if len(set(check.words(text))) > 2 or not untouched(ours, source, finding["box"]):
            return False
        near = [r["text"] for r in page.get("retained_effects") or []
                if min(u, r["x"] + r["w"]) > max(x, r["x"]) and min(v, r["y"] + r["h"]) > max(y, r["y"])]
        size = np.median([b[3] - b[1] for _, b in english]) if english else 0
        # Read once more, the same strokes can give another word. Their place says it is that effect.
        covered = any((min(u, r["x"] + r["w"]) - max(x, r["x"])) * (min(v, r["y"] + r["h"]) - max(y, r["y"]))
                      > 0.6 * r["w"] * r["h"] for r in page.get("retained_effects") or [] if r["text"] in near)
        return covered or check.named(text, suppressed + near) or (
            size and v - y > 1.5 * size and not any(w in known for w in check.words(text)))
    if finding["kind"] == "missing text":
        return len(set(check.words(finding["text"]))) <= 2 and check.named(finding["text"], suppressed)
    if finding["kind"] in ("lost ink", "cut line", "smudged"):  # where English letters that effect
        return any(len(set(check.words(t))) <= 2 and check.named(t, suppressed) and x >= a - 4 and y >= b - 4
                   and u <= c + 4 and v <= d + 4 for t, (a, b, c, d) in english)
    return False


def printed_shades(ours, ref, source, titles=()):
    """Where English prints a logo in smooth greys and our page shows the very same.

    titles are the boxes in which the title of the series was read. On a busy drawing its shades alone are hard to find.
    """
    logo = title_logo.shaded(ref, source)
    for x, y, u, v in titles:
        m = round(0.25 * (v - y))
        logo[max(0, y - m) : v + m, max(0, x - m) : u + m] = True
    if not logo.any():
        return logo
    soft = lambda image: cv2.GaussianBlur(image.astype("f"), (0, 0), 3)
    return qa.grow(logo, len(ref) // 200) & (cv2.blur(np.abs(soft(ours) - soft(ref)), (15, 15)) < 14)


def small_print(ours, ref, report):
    """Print too small to read again, wherever our page shows it otherwise than English does."""
    if not transplant.uncertain_small_print(report, len(ours)):
        return []
    skipped = {tuple(line["box"]) for line in report["lines"] if line.get("skipped") == "no isolated dark type"}
    found = []
    for text, box in {(line["text"], tuple(line["box"])) for line in report["ocr_disagreements"]}:
        x, y, u, v = box
        if box not in skipped or y < 0 or x < 0 or min(ours[y:v, x:u].shape) < 5:
            continue
        # Compared as coarsely as the scan is, since our print is sharper on purpose.
        a, b = (cv2.GaussianBlur(i.astype("f"), (0, 0), 1.2)[y:v, x:u].ravel() for i in (ours, ref))
        like = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else 0.0
        if like < 0.9:
            found.append(dict(kind="small print", box=list(box), text=text, strength=round(100 * (1 - like), 1)))
    return found


def spoiled(ours, base, ref, seen, english, least=250, shades=None, source=None):
    """Where the finishing pass left the page worse than it was: washed out tone, flat grey, torn lines."""
    free = seen.copy()
    for text, (x, y, u, v) in english:  # Type which was set anew is compared letter by letter.
        if check.words(text):
            free[max(0, y - 12) : v + 12, max(0, x - 12) : u + 12] = False
    worse = retype.harmed(ours, base, ref) & free
    if source is not None and worse.any():  # A fill with a wavy edge is no measure for the new one.
        x, y, w, h = cv2.boundingRect(worse.astype("uint8"))
        pad = 120
        sl = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
        worse[sl] &= ~qa.grow(qa.false_lines(base[sl], ref[sl], source[sl]), 8)
    grey = retype.flat_grey(ours) & ~retype.flat_grey(base) & seen
    if shades is not None:
        grey &= ~shades
    tone = np.abs(ours.astype("f") - base)
    return check.spots(worse, tone, least, "worse than before") + check.spots(grey, tone, 60, "flat grey")


def printed(finding, ours, prints):
    """Whether another edition prints just what our page shows there, where English shows an effect."""
    if finding["kind"] not in ("lost ink", "cut line", "smudged"):
        return False
    import page_audit

    x, y, u, v = finding["box"]
    sl = np.s_[max(0, y - 12) : v + 12, max(0, x - 12) : u + 12]
    here = np.s_[y - sl[0].start : v - sl[0].start, x - sl[1].start : u - sl[1].start]
    return any(valid[sl].all() and np.percentile(np.abs(page_audit.excess(ours[sl], image[sl]))[here], 99) < 30
               for image, valid in prints)


def beside_effect(finding, effects, share=0.7):
    """Whether a loss lies on a whole effect of the foreign edition, where English shows its own."""
    x, y, u, v = finding["box"]
    return finding["kind"] in ("lost ink", "cut line", "smudged") and float(effects[y:v, x:u].mean()) > share


def closing_plate(finding, read, rows, height):
    """The closing plate of the foreign edition: it shows the English words now, or was cleared.

    No English page has a drawing to compare with there.
    """
    x, y, u, v = finding["box"]
    for r in rows:
        if r["y"] < 0.82 * height or not transplant.SRC_END.search(r["text"]):
            continue
        a, b, c, d = r["x"] - 1.5 * r["h"], r["y"] - 0.8 * r["h"], r["x"] + r["w"] + 1.5 * r["h"], r["y"] + 1.8 * r["h"]
        if not (a <= (x + u) / 2 <= c and b <= (y + v) / 2 <= d):
            continue
        if finding["kind"] == "foreign text":
            return bool(transplant.END_PLATE.search(finding["text"]))
        shown = any(transplant.END_PLATE.search(t) and min(c, k[2]) > max(a, k[0]) and min(d, k[3]) > max(b, k[1])
                    for t, k in read)
        # The drawing put there comes from another edition, so it is no shifted copy of ours.
        return shown or finding["kind"] in ("closing drawing", "possible displaced duplicate")
    return False


def lost_print(ours, base, source, ref, english, prints, passed=True):
    """The first pass's own look at the print around the letters, repeated on the finished page.

    What was there before has passed that look already. So only new damage of some size holds
    the page. Anything else it sees is noted. A page it withheld has not passed, so there all of it counts.
    """
    src_energy = cv2.blur(cv2.absdiff(source, cv2.GaussianBlur(source, (0, 0), 1.2)).astype(np.float32), (15, 15))
    guide_tone = cv2.blur(ref.astype(np.float32), (15, 15))
    faded_ours = qa.faded_print(source, ref, ours, src_energy=src_energy, guide_tone=guide_tone)
    issues, faint = qa.audit_print(source, ref, ours, [b for _, b in english], prints, faded=faded_ours)
    new = faded_ours.copy()
    if passed:
        new &= ~qa.grow(qa.faded_print(source, ref, base, src_energy=src_energy, guide_tone=guide_tone), 2)
    for _, (x, y, u, v) in english:
        new[max(0, y - 4) : v + 4, max(0, x - 4) : u + 4] = False
    # A title drawn in heavy black, which no reader takes for text, has soft edges in English as well.
    solid = cv2.morphologyEx((ref < 80).astype("uint8"), cv2.MORPH_OPEN, np.ones((11, 11), "uint8")) > 0

    def harmless(item):
        if "pixels" not in item:
            return False
        x, y, u, v = item["box"]
        here, there = (cv2.GaussianBlur(i[y:v, x:u].astype("f"), (0, 0), 2) for i in (ours, ref))
        return (new[y:v, x:u].sum() < 1200 * (len(ours) / 2100) ** 2
                or solid[y:v, x:u].mean() > 0.35 and np.abs(here - there).mean() < 14)

    return [dict(kind="faint texture" if item in faint or harmless(item) else ", ".join(item["checks"]),
                 box=[int(v) for v in item["box"]], text="", strength=int(item.get("pixels", 9)))
            for item in issues + faint]


def taken_over(finding, ours, base, ref):
    """Whether what changed there now is the English scan itself, in which softness is no damage.

    Only asked where the second pass says that it took a whole picture from English.
    """
    x, y, u, v = finding["box"]
    changed = cv2.absdiff(ours, base)[y:v, x:u] > 24
    return (finding["kind"] in ("worse than before", "flat grey", "lost background detail")
            and changed.any() and float((cv2.absdiff(ours, ref)[y:v, x:u][changed] < 12).mean()) > 0.9)


def left_beyond(ours, source, seen, rows):
    """What still stands of foreign notes in the margin which the English scan has cut off."""
    left = []
    for a, b, c, d in retype.notes_beyond(source, seen, rows):
        ink = (ours[b:d, a:c] < 140) & (source[b:d, a:c] < 160)
        if ink.sum() > 25:
            left.append(dict(kind="foreign text", box=[a, b, c, d], text="note in the margin", strength=1))
    return left


def left_foreign(ours, source, ref, rows, english):
    """Lines of the foreign page which still stand on ours, though our page was not read that way.

    Small or slanted words are read on one page and missed on the next. Their print tells as well.
    """
    left = []
    for r in rows:
        box = [max(0, int(v)) for v in (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"])]
        x, y, u, v = box
        if len(check.plain(r["text"])) < 4 or not untouched(ours, source, box):
            continue
        there = [check.plain(t) for t, k in english if min(u, k[2]) > max(x, k[0]) and min(v, k[3]) > max(y, k[1])]
        if not any(check.alike(check.plain(r["text"]), t) >= 0.6 for t in there):
            left.append(dict(kind="foreign text", box=box, text=r["text"], strength=1))
    return check.confirmed(left, ours, ref, 0.1)


def judge_page(job):
    return judged(job, need_enlarged=False)[0]


def sharp_words(soft, hard, ref, boxes):
    """The enlarged scan made like the print, but with its English words as sharp as the model draws them."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ref < 140).astype("uint8"))
    inside = np.zeros(ref.shape, bool)
    for x, y, u, v in boxes:
        inside[max(0, y - 3) : v + 3, max(0, x - 3) : u + 3] = True
    glyph = (np.bincount(labels[inside], minlength=n) > 0.7 * stats[:, 4]) & (stats[:, 4] > 12)
    glyph[0] = False
    share = cv2.GaussianBlur(qa.grow(glyph[labels], 3).astype("f"), (0, 0), 1)
    return np.rint(soft * (1 - share) + hard * share).astype("uint8")


def judged(job, need_enlarged=True):
    """The findings of one page, and the images and lines needed to mend it."""
    k, files = job["page"], job["files"]
    ours, base, source = (cv2.imread(str(files[n]), 0) for n in ("ours", "base", "source"))
    whole = lambda kind, text="": [dict(kind=kind, box=[0, 0, 9, 9], text=text, strength=9, page=k + 1)]
    if ours is None or base is None or source is None or not ours.shape == base.shape == source.shape:
        return whole("page size"), None
    if job["report"].get("shared_title"):  # The foreign page itself, which holds the same few words.
        return ([] if np.array_equal(ours, source) else whole("altered title page")), None
    # English spreads are read from right to left.
    pages = [(cv2.imread(str(f), 0), rows) for f, rows in reversed(job["english"])]
    guide = np.hstack([p for p, _ in pages])
    ref, warp, agreement = retype.register(base, guide)
    if ref is None or agreement < 0.8:
        return whole("not aligned", f"{agreement:.2f}"), None
    ref_u8 = ref.astype("uint8")
    ref_clip = np.clip(ref, 0, 255).astype("uint8")
    printed_source, printed_base = source, base
    height, width = ours.shape
    seen = cv2.warpAffine(np.full(guide.shape, 255, "uint8"), warp, (width, height),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    wide = seen
    seen = cv2.erode(seen.astype("uint8"), np.ones((13, 13), "uint8"), borderValue=0) > 0
    english, offset = [], 0
    for page, rows in pages:
        rows = [dict(r, x=r["x"] + offset) for r in rows]
        for row, rect in zip(rows, transplant.word_boxes_small(rows, warp)):
            if item := qa.line_box(rect, 1.0, ours.shape):
                english.append((row["text"], [int(v) for v in item[0]]))
        offset += page.shape[1]
    area = cv2.imread(str(job["mended"]), 0) if Path(job.get("mended") or "-").is_file() else None
    enlarged = None
    if need_enlarged or area is not None:
        enlarged = english_print.laid([p for p, _ in pages], warp, ours.shape)
        if enlarged is not None:
            # As hard as the model draws it, a mended spot would stand out more than most faults.
            tone = [cv2.GaussianBlur(i.astype("f"), (0, 0), 3) for i in (source, ref)]
            shared = (np.abs(tone[0] - tone[1]) < 22) & wide
            hard, enlarged = enlarged, retype.like_print(enlarged, source, shared, ref_clip, source_soft3=tone[0])
            if enlarged is not hard:
                enlarged = sharp_words(enlarged, hard, ref, [b for _, b in english])
    if area is not None:
        base, source = (mending.expected(i, ref_u8 if enlarged is None else enlarged, area > 0) for i in (base, source))
    if job["retype"].get("badge"):
        # The second pass took the badge of the foreign edition away. The page is compared with what was under it.
        laid = english_print.laid([p for p, _ in pages], warp, ours.shape)
        told = [(text, box, None, box[3] - box[1]) for text, box in english]
        # Words which the first pass painted over too pale were drawn anew as well. Only its page shows that.
        if ended := next((e for page in (printed_source, printed_base) if (e := retype.before_the_end(
                printed_source, job["source_read"], told, ref, wide, laid, page))), None):
            clean, rows, hidden = ended
            source, base, job = np.where(hidden, clean, source), np.where(hidden, clean, base), dict(job, source_read=rows)
    # The closing words can be read twice, once whole and once only the first of them.
    lines = [(t, b, None, b[3] - b[1] - 8) for t, b in english]
    pieces = [english[i] for i in closing.plate_lines(ours.shape, lines)]
    plate = lambda text, box: (text, box) in pieces or transplant.END_PLATE.search(text) and box[1] > 0.85 * height
    seen &= ~closing.strip_of(ref_clip, lines, 14)
    for text, (x, y, u, v) in english:
        if plate(text, (x, y, u, v)):
            seen[max(0, y - 45) :, max(0, x - 70) : u + 70] = False
    # Japanese effects which the foreign edition redrew are missing on our page on purpose.
    names = retype.effect_labels(english, job["report"].get("suppressed_labels"))
    # The same word can also be one which the first pass lettered in English. That has to be there.
    placed, where = retype.placed_names(ref_u8, source, base, names)
    # The lettering pass went by the same look. What the first pass shows is no missing effect.
    others = [b for _, b in english if not any(b is k for _, k in names)]
    missing = np.logical_and(*retype.redrawn_effects_all(ref_u8, source, (ours, base), [b for _, b in names], others))
    seen &= ~missing | where
    read = [(r["text"], [int(r["x"]), int(r["y"]), int(r["x"] + r["w"]), int(r["y"] + r["h"])]) for r in job["read"]]
    records = job["retype"].get("records", [])
    found = check.art(ours, ref, source, seen)
    found += check.confirmed(check.text(read, [e for e in english if not plate(*e)], job["known"]), ours, ref)
    boxes = [b for _, b in read] + [b for _, b in english]
    told = [f["box"] for f in found if f["kind"] == "foreign text"]
    found += [f for f in left_foreign(ours, source, ref_u8, job["source_read"], english)
              if not any(min(f["box"][2], b[2]) > max(f["box"][0], b[0]) and
                         min(f["box"][3], b[3]) > max(f["box"][1], b[1]) for b in told)]
    found += left_beyond(ours, source, wide, job["source_read"])
    cut = retype.cut_words(ours, source, ref_u8, wide, job["source_read"]) & (ours < 160)
    if cut.sum() > 60:
        ys, xs = np.nonzero(cut)
        found.append(dict(kind="foreign text", box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                          text="cut at the edge", strength=int(cut.sum())))
    found += mixed_art.found(ours, source, ref_u8, seen, boxes + [
        (r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]) for r in job["source_read"]])
    found += check.lines(ours, ref, records) + check.marks(ours, ref_u8, records)
    # Lines which kept the print of the first pass are read letter by letter as well.
    # What was found not to stand there, as a kept effect says it, is no print to read.
    absent = set(job["retype"].get("absent") or ())
    kept = check.kept_lines([e for e in english if not plate(*e) and e[0] not in absent
                             and not any(e[1] == k for _, k in names)],
                            records, job["known"])
    found += check.broken(ours, ref_u8, records + kept, read, english, source)
    strip = qa.grow(retype.foreign_plate(ours.shape, job["source_read"]), 70)  # Taken away on purpose.
    found += spoiled(ours, base, ref_u8, seen & ~strip, english,
                     shades=printed_shades(ours, ref_u8, source, job["retype"].get("titles") or ()), source=source)
    found += [dict(kind="wrong shade", box=box, area=size, strength=round(off, 1))
              for box, size, off in retype.wrong_shade(ours, printed_source, ref_u8, seen & ~strip)]
    found += check.torn(ours, ref_u8, source, seen,
                        [b for t, b in english if check.words(t)])
    odd = check.spelling(records, job["known"])
    slips = [f["box"] for f in odd if letter_check.slip(f["text"].split(" in ")[0], job["known"])]
    found += odd + letter_check.wrong(ours, ref, records, slips)
    found += small_print(ours, ref_u8, job["report"])
    editions = functools.cache(lambda: transplant.Donors(job["donors"]).for_page(source, job["report"]["source"])
                               if job["donors"] else [])
    found += lost_print(ours, base, source, ref_u8, english, editions if job["donors"] else None,
                        job["report"].get("reason") != check.WITHHELD)
    for sl, piece, text in retype.letter_tips(ours, base, records):
        ys, xs = np.nonzero(piece)
        x, y = int(xs.min()) + sl[1].start, int(ys.min()) + sl[0].start
        found.append(dict(kind="letter tip", box=[x, y, x + int(np.ptp(xs)) + 1, y + int(np.ptp(ys)) + 1],
                          text=text, strength=int(piece.sum())))
    if job["retype"].get("english_pictures"):
        found = [f for f in found if not taken_over(f, ours, base, ref_u8)]
    if job["retype"].get("skipped"):
        found += whole("page left out", job["retype"]["skipped"])
    rows = [(t, b, None, b[3] - b[1] - 8) for t, b in english]
    if closing.zone(ours.shape, rows).any():
        found += check.under_plate(ours, source, job["source_read"], rows)
    if job["retype"].get("closing") == "none":
        found += check.closing_rest(ours, source, rows)
    strips, leftover, cleared = closing.plate_lines(ours.shape, rows), [], np.zeros(ours.shape, bool)
    if strips or any(transplant.SRC_END.search(r["text"]) for r in job["source_read"]):
        told = [r[1] for i, r in enumerate(rows) if i not in strips], closing.without_strip_of(ref, rows)
        leftover = check.words_left(ours, source, job["source_read"], *told)
        cleared = qa.grow(cv2.absdiff(closing.on_even_ground(source, source, job["source_read"], *told), source) > 60, 6)
    # Foreign closing words on plain paper are gone on purpose, and what the first pass left of them as well.
    def taken_away(f):
        x, y, u, v = f["box"]
        lost = (cv2.absdiff(ours, base) > 60)[y:v, x:u]
        return f["kind"] in check.INK and lost.any() and cleared[y:v, x:u][lost].mean() > 0.8 and (ours[y:v, x:u][lost] > 200).mean() > 0.8
    found = [f for f in found if not taken_away(f)]
    found = [f for f in found if not closing_plate(f, read, job["source_read"], height)
             and not kept_effect(f, ours, source, job["report"], english, job["known"],
                                    [b for _, b in placed])]
    if any(f["kind"] in ("lost ink", "cut line", "smudged") for f in found):
        effects = retype.kept_effects(ref_u8, source, ours)
        # What an effect left of an English letter beside it was taken away on purpose.
        rest, count = retype.without_torn_letters(base, source, ref_u8, qa.grow(effects, 14))
        gone = rest != base if count else np.zeros(base.shape, bool)
        found = [f for f in found if not beside_effect(f, effects)
                 and not (f["kind"] in ("lost ink", "cut line") and beside_effect(f, gone, 0.35))]
    found += leftover + check.erased_lines(ours, ref_u8, source, seen & ~retype.near_words(
        ours.shape, job["source_read"], wide=True) & ~retype.closing_corner(ours.shape, rows))
    if job["donors"] and any(f["kind"] in ("lost ink", "cut line", "smudged") for f in found):
        prints = [(d[0], d[1] > 0) for d in editions()]
        found = [f for f in found if not printed(f, ours, prints)]
    # A repair copies from English, which shows its closing strip there, with a frame wider than its words.
    usable = seen & ~retype.closing_corner(ours.shape, rows)
    return [dict(f, page=k + 1) for f in found], (ours, printed_source, ref_u8, usable, records, enlarged)


def helps(before, after):
    """Soft English in a sharp page is itself a flaw, so a repair has to settle most of what was wrong."""
    return after < check.BAD_PAGE and after < before or after <= before / 2


def mend_page(job):
    """Replace what makes a page bad with the English scan. Returns the findings which are left.

    The page is only changed if it is better afterwards. Otherwise it returns None.
    """
    found, parts = judged(job)
    if parts is None:
        return None
    ours, source, ref, seen, records, enlarged = parts
    target, place = Path(job["files"]["ours"]), Path(job["mended"])
    place.parent.mkdir(exist_ok=True)
    trial, where = (place.with_name(f"{place.stem}-{n}.png") for n in ("trial", "area"))
    best = None
    try:
        for reach in (40, 120):
            if (made := mending.mended(ours, source, ref, seen, [f for f in found if check.blocking(f)],
                                       records, reach, enlarged)) is None:
                break
            cv2.imwrite(str(trial), made[0])
            cv2.imwrite(str(where), made[1].astype("uint8") * 255)
            if (rows := transplant.EnglishWords([trial], scale=1, script=job.get("script", transplant.LATIN)).result()) is None:
                raise RuntimeError("OCR unavailable")
            left = judge_page(dict(job, files=dict(job["files"], ours=trial), read=rows.get(trial, []), mended=where))
            if helps(check.score(found), check.score(left)) and (
                    best is None or check.score(left) < check.score(best)):
                where.replace(place)  # First, so that an interruption leaves no change without its record.
                trial.replace(target)
                best = left
                if check.score(best) < check.BAD_PAGE:
                    break
    finally:
        trial.unlink(missing_ok=True)
        where.unlink(missing_ok=True)
    return best


def judge(english, source, base, finished, workers=3, donors=(), mend=True):
    """Every finding of a chapter. base is the folder of the first pass, with verification.json.

    With mend, a bad page is changed where that makes it better."""
    pages = lambda d: sorted(p for p in Path(d).iterdir() if p.suffix.lower() in transplant.IMG_EXT)
    english, source, base, finished = pages(english), pages(source), Path(base), Path(finished)
    report = json.loads((base / "verification.json").read_text())["pages"]
    typeset = {r["page"]: r for r in json.loads((finished / "retype.json").read_text())}
    ours = [finished / f"{p['first_output']:03}.png" for p in report]
    used = [k for k, p in enumerate(report) if check.judgeable(p)]
    if not used or len(pages(finished)) != len(report) or sorted(typeset) != list(range(1, len(report) + 1)):
        raise ValueError("finished pages do not match the first pass")
    english_print.prepare(english)
    reads = [transplant.EnglishWords(english), transplant.EnglishWords(ours, scale=1)]
    foreign, script = transplant.foreign_words(source)
    # What is left of the foreign text has to be noticed on our page, whatever its letters are.
    script = re.compile(f"{transplant.LATIN.pattern}|{script.pattern}")
    reads[1].script = script
    words, mine = (r.result() for r in reads)
    if not words or not mine or not foreign:
        raise RuntimeError("OCR unavailable")
    own = Counter(w for rows in words.values() for r in rows for w in check.words(r["text"]))
    known = set(block_type.vocabulary()) | {w for w, n in own.items() if n > 2}
    jobs = []
    for k in used:
        p = report[k]
        src = source[p["source"]]
        jobs.append(dict(page=k, english=[(english[i], words.get(english[i], [])) for i in p["english"]],
                         files=dict(ours=ours[k], base=base / ours[k].name, source=src), read=mine.get(ours[k], []),
                         source_read=foreign.get(src, []), report=p, retype=typeset[k + 1], known=known, script=script,
                         mended=mending.record(finished, ours[k].name), donors=[str(d) for d in donors]))
    cv2.setNumThreads(1)
    gc.freeze()
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        found = list(pool.map(judge_page, jobs))
        bad = [n for n, page in enumerate(found) if mend and check.score(page) >= check.BAD_PAGE]
        for n, left in zip(bad, pool.map(mend_page, [jobs[n] for n in bad])):
            if left is not None:
                print(f"mended p{jobs[n]['page'] + 1}: score {check.score(found[n])} -> {check.score(left)}")
                found[n] = left
    return [f for page in found for f in page] + unlettered(report, typeset)


def unlettered(report, typeset):
    """Pages whose new lettering was thrown away as a whole. They still carry the soft one of the scan."""
    return [dict(kind="not lettered", box=[0, 0, 200, 200], text="", strength=int(typeset[k + 1]["stray"]), page=k + 1)
            for k, page in enumerate(report) if check.judgeable(page) and typeset[k + 1].get("stray")
            and not typeset[k + 1].get("retyped")]


def sheet(found, source, finished, report, path):
    """Crops of the findings, foreign page beside ours, so that a held chapter needs one look."""
    rows = []
    for f in found[:24]:
        page = report[f["page"] - 1]
        x, y, u, v = f["box"]
        cx, cy, w, h = (x + u) // 2, (y + v) // 2, max(160, (u - x) // 2 + 40), max(80, (v - y) // 2 + 30)
        pair = []
        for file in (source[page["source"]], Path(finished) / f"{page['first_output']:03}.png"):
            image = np.pad(cv2.imread(str(file), 0), ((h, h), (w, w)), constant_values=128)[cy : cy + 2 * h, cx : cx + 2 * w]
            scale = min(600 / image.shape[1], 400 / image.shape[0], 1.5)
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            tile = np.full((image.shape[0], 610), 128, "uint8")
            tile[:, : image.shape[1]] = image
            pair.append(tile)
        label = np.full((24, 1220), 255, "uint8")
        cv2.putText(label, f"p{f['page']} {f['kind']} {f.get('text', '')[:60]} {f['strength']}", (4, 17), 0, 0.55, 0, 1, cv2.LINE_AA)
        rows += [label, np.hstack(pair)]
    if rows:
        cv2.imwrite(str(path), np.vstack(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("english", "source", "base", "finished", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--donor", type=Path, action="append", default=[], help="another edition of the chapter")
    ap.add_argument("--workers", type=int, default=3, help="pages judged at once (about 0.7 GB of memory each)")
    a = ap.parse_args(argv)
    found = judge(a.english, a.source, a.base, a.finished, a.workers, donors=a.donor)
    a.output.write_text(json.dumps(found, indent=1, ensure_ascii=False))
    held = [f for f in found if check.blocking(f)]
    for f in found:
        print("HOLD" if f in held else "note", f"p{f['page']}", f["kind"], f["box"], f.get("text", ""), f["strength"])
    pages = lambda d: sorted(p for p in d.iterdir() if p.suffix.lower() in transplant.IMG_EXT)
    sheet(held, pages(a.source), a.finished,
          json.loads((a.base / "verification.json").read_text())["pages"], a.output.with_suffix(".png"))
    for page, score in check.scores(found).items():
        print(f"score p{page} {score}", "unusable" if score >= check.UNUSABLE else "flawed" if score >= check.BAD_PAGE else "good enough")
    print("held" if held else "clean", len(held), "blocking,", len(found) - len(held), "noted")
    return 3 if held else 0


if __name__ == "__main__":
    cv2.setNumThreads(1)
    sys.exit(main())
