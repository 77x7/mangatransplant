"""Replace scanned English lettering on finished pages with real type.

For chapters whose art is already sharp, such as pages built from an Indonesian print.
Without --source only the lines which are typeset change. With it, art which was filled in
under removed foreign lettering is rebuilt first. Everything else keeps its exact bytes.
"""

import argparse
import difflib
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

import margin_repair
import second_reader
import transplant
import visual_qa as qa

IMAGES = (".png", ".jpg", ".jpeg", ".webp")


def load(folder_or_zip):
    """(name, encoded bytes) of every page in reading order."""
    path = Path(folder_or_zip)
    if path.is_dir():
        # A render keeps its held pages in a folder of their own.
        files = sorted((p for p in [*path.iterdir(), *path.glob("held/*")] if p.suffix.lower() in IMAGES),
                       key=lambda p: p.name)
        return [(p.name, p.read_bytes()) for p in files]
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(IMAGES))
        return [(n, z.read(n)) for n in names]


def decode(data, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.frombuffer(data, "uint8"), flag)


def thumb(gray, size=(96, 140)):
    a = cv2.GaussianBlur(cv2.resize(gray, size, interpolation=cv2.INTER_AREA), (0, 0), 1).astype("f")
    return a - a.mean()


def alike(a, b):
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-3))


def partner(page, english):
    """Indices of the English page, or right and left half of a spread, showing this page."""
    height, width = page.shape
    best = (0.0, ())
    if width < 1.1 * height:
        choices = [(i,) for i in range(len(english))]
    else:
        choices = [(i,) for i, e in enumerate(english) if e.shape[1] > 1.1 * e.shape[0]]
        choices += [(i, i + 1) for i in range(len(english) - 1)
                    if english[i].shape == english[i + 1].shape]
    mine = thumb(page)
    for choice in choices:
        # Japanese order: the first of two pages is on the right.
        joined = np.hstack([english[i] for i in reversed(choice)])
        best = max(best, (alike(mine, thumb(joined)), choice))
    return best if best[0] > 0.6 else (best[0], ())


def register(page, guide):
    """Warp English onto the page. Returns the warped scan, the matrix and the match."""
    height, width = page.shape
    scale = np.float32([[guide.shape[1] / width, 0, 0], [0, guide.shape[0] / height, 0]])
    small = 0.5
    size = (round(width * small), round(height * small))
    a = cv2.GaussianBlur(cv2.resize(page, size, interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype("f")
    b = cv2.GaussianBlur(cv2.resize(guide, size, interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype("f")
    move = np.eye(2, 3, dtype="f")
    try:
        match, move = cv2.findTransformECC(a, b, move, cv2.MOTION_AFFINE, (3, 80, 1e-5), None, 5)
    except cv2.error:
        return None, None, 0.0
    move[:, 2] /= small
    full = np.vstack([scale, [0, 0, 1]]) @ np.vstack([move, [0, 0, 1]])
    warp = full[:2].astype("f")
    ref = cv2.warpAffine(guide, warp, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return ref, warp, float(match)


def settle(ref, page, lines):
    """Move each printed line of the guide onto the same line of the page.

    The lettering was pasted with local corrections, so one page transform is not exact.
    """
    guide, kept = ref.copy(), []
    for text, box, poly, height in lines:
        x, y, u, v = box
        m = 7
        if x < m or y < m or u + m > page.shape[1] or v + m > page.shape[0]:
            kept.append((text, box, poly, height, 0.0))
            continue
        want = cv2.GaussianBlur(ref[y:v, x:u], (0, 0), 1).astype("f")
        field = cv2.GaussianBlur(page[y - m : v + m, x - m : u + m], (0, 0), 1).astype("f")
        score = cv2.matchTemplate(field, want, cv2.TM_CCOEFF_NORMED)
        _, best, _, (dx, dy) = cv2.minMaxLoc(score)
        if best > 0.8 and (dx != m or dy != m) and best > score[m, m] + 0.01:
            guide[y + dy - m : v + dy - m, x + dx - m : u + dx - m] = ref[y:v, x:u]
            box = (x + dx - m, y + dy - m, u + dx - m, v + dy - m)
        kept.append((text, box, poly, height, float(best)))
    return guide, kept


def without_specks(letters, ref, lines):
    """Drop specks of the drawing which pass for a stray dot. Real marks stand in clean white."""
    limit = max((h for *_, h in lines), default=0) ** 2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(letters.astype("uint8"))
    white = np.bincount(labels[ref > 200], minlength=n) / stats[:, 4]
    keep = (stats[:, 4] >= 0.5 * limit) | (white > 0.3)
    keep[0] = False
    return keep[labels]


def is_logo(line, series):
    """OCR often loses a letter of a drawn logo."""
    text = line[0].strip().lower()
    return bool(series) and line[3] > 50 and difflib.SequenceMatcher(None, text, series.lower()).ratio() > 0.8


def rebuild_art(page, ref, sources, lines, seen, series=""):
    """Replace the fill under removed foreign lettering by print of the same page.

    seen marks where the English scan really shows something. Its crop can be tighter.
    """
    import print_mosaic
    import print_quilt

    pairs = [(alike(thumb(page), thumb(s)), i) for i, s in enumerate(sources) if s.shape == page.shape]
    if not pairs or max(pairs)[0] < 0.6:
        return page, dict(art="no source page")
    source = sources[max(pairs)[1]]
    # The series logo is a drawing. It is never typeset, so it must not be kept as lettering.
    lines = [r for r in lines if not is_logo(r, series)]
    letters = without_specks(print_mosaic.lettering_zone(ref, lines), ref, lines)
    hole, drawn = (m & seen for m in print_quilt.damaged_texture(source, ref, page, letters))
    cleared = print_quilt.clear_plain(source, ref, page, letters)
    page = np.where(seen, cleared, page)
    if not (hole | drawn).any():
        return page, dict(rebuilt=0)
    out, real = print_quilt.rebuild(source, ref, page, hole, print_quilt.bare_art(source, ref, letters),
                                    lines=drawn)
    return out, dict(rebuilt=int((hole | drawn).sum()),
                     real_print=round(float(real[hole].mean()), 3) if hole.any() else 0.0)


def clear_plate(page, ref, rows):
    """Remove the source edition's closing caption. English has bare paper or its own plate there."""
    done = 0
    height, width = page.shape
    marks = [r for r in rows if transplant.SRC_END.search(r["text"]) and r["y"] > 0.85 * height]
    if not marks:
        return done
    top = min(r["y"] for r in rows if r["y"] > 0.85 * height and any(
        abs(r["y"] - m["y"]) < 3 * max(m["h"], r["h"]) for m in marks))
    # Everything below the last panel border belongs to the plate. Slanted captions can reach
    # into the panel, so only the closing words themselves limit the search.
    dark = np.flatnonzero((page[: int(min(m["y"] for m in marks)) + 1] < 110).mean(1) > 0.6)
    start = (int(dark[-1]) + 3) if len(dark) and dark[-1] > 0.8 * height else int(top) - 12
    strip = page[start:]
    done = int((strip < 250).sum())
    strip[:] = 255
    return done


def on_black(ref, line):
    """Whether a line is white lettering on solid black. A white keyline does not count."""
    text, (x, y, u, v), poly, height = line
    zone = np.zeros(ref.shape, "uint8")
    cv2.fillConvexPoly(zone, np.asarray(poly, "int32") + np.int32([x, y]), 1)
    zone = zone > 0
    around = qa.grow(zone, 4) & ~zone
    light = float((ref[zone] > 128).mean()) if zone.any() else 0
    if not 0.05 < light < 0.5 or float((ref[around] < 60).mean()) <= 0.85:
        return False
    # Black letters in a white keyline are islands, one for each letter. In white lettering
    # only a few letters such as O enclose a tall piece of black.
    window = np.s_[max(0, y - 4) : v + 4, max(0, x - 4) : u + 4]
    dark = (ref[window] < 128).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    inside = np.bincount(labels[zone[window]], minlength=n) > 0.95 * stats[:, 4]
    tall = inside & (stats[:, 3] > 0.45 * height)
    tall[0] = False
    return tall.sum() < 0.6 * max(1, sum(c.isalnum() for c in text))


def retype_page(typesetter, data, english, words, sources=(), found=()):
    """Returns (new image or None, report)."""
    image = decode(data)
    page = image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    report = {"size": list(page.shape)}
    if page.shape[0] < 1500:
        return None, dict(report, skipped="small page")
    if page.shape[1] > 1.1 * page.shape[0] and page.shape[0] < 2000:
        return None, dict(report, skipped="insert")
    score, choice = partner(page, english)
    report.update(match=round(score, 3), english=list(choice))
    if not choice:
        return None, dict(report, skipped="no English page")
    guide = np.hstack([english[i] for i in reversed(choice)])
    ref, warp, agreement = register(page, guide)
    report["registered"] = round(agreement, 3)
    if ref is None or agreement < 0.8:
        return None, dict(report, skipped="not aligned")
    lines, offset = [], 0
    for i in reversed(choice):
        rows = [dict(w, x=w["x"] + offset) for w in words[i]]
        rects = transplant.word_boxes_small(rows, warp)
        for row, rect in zip(rows, rects):
            item = qa.line_box(rect, 1.0, page.shape)
            if item:
                lines.append((row["text"], *item))
        offset += english[i].shape[1]
    lines = margin_repair.tidy_lines(lines, ref)
    lines += [r for r in margin_repair.unread(ref, lines, margin_repair.glyph_reader(typesetter)) if r[0]]
    original = page.copy()
    if sources:
        height, width = page.shape
        seen = cv2.warpAffine(np.full(guide.shape, 255, "uint8"), warp, (width, height),
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        page, art = rebuild_art(page, ref, list(sources), lines, cv2.erode(
            seen.astype("uint8"), np.ones((5, 5), "uint8"), borderValue=1) > 0, typesetter.series)
        report.update(art)
        same = [i for i, s in enumerate(sources) if s.shape == page.shape]
        if same and found:
            i = max(same, key=lambda i: alike(thumb(original), thumb(sources[i])))
            report["plate"] = clear_plate(page, ref, found[i])
            if report["plate"]:
                lines = [r for r in lines if not transplant.END_PLATE.search(r[0])]
    ref, settled = settle(ref, page, lines)
    # Only lettering which stands on the page already may be replaced.
    lines = [row[:4] for row in settled if row[4] > 0.8]
    report["absent"] = [row[0] for row in settled if row[4] <= 0.8]
    before, out = page.copy(), page.copy()
    # The typesetter knows black ink on white, so white lettering is set on the negative.
    white = [r for r in lines if on_black(ref, r)]
    records = typesetter.apply(ref, out, [r for r in lines if not any(r is w for w in white)],
                               np.ones(page.shape, bool), contours=[],
                               reader=lambda g, l: second_reader.check(g, l, 2))
    if white:
        negative = 255 - out
        records += [dict(r, white=True) for r in typesetter.apply(
            255 - ref, negative, white, np.ones(page.shape, bool), contours=[],
            reader=lambda g, l: second_reader.check(g, l, 2))]
        out = 255 - negative
    near = np.zeros(page.shape, bool)
    for _, (x, y, u, v), _, h in lines:
        m = round(1.7 * h)
        near[max(0, y - 6) : v + 6, max(0, x - m) : u + m] = True
    changed = out != before
    total = out != original
    report.update(
        lines=len(lines), typeset=sum(bool(r["accepted"]) for r in records),
        stray=int((changed & ~near).sum()), changed=int(changed.sum()),
        records=[{k: r.get(k) for k in ("text", "box", "accepted", "family", "face", "score", "reason",
                                        "reading", "glyphs", "second_reader", "white")} for r in records])
    if not total.any() or report["stray"]:
        return None, report
    if image.ndim == 2:
        return out, report
    result = image.copy()
    result[..., :3][total] = out[total][:, None]
    return result, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("english")
    ap.add_argument("chapter", help="finished chapter, CBZ or folder")
    ap.add_argument("output", help="new folder for the pages and report")
    ap.add_argument("--source", help="folder of the sharp foreign pages, to rebuild art under their text")
    ap.add_argument("--series", required=True)
    ap.add_argument("--vector-fonts", required=True)
    ap.add_argument("--type-model", required=True)
    ap.add_argument("--font-inventory", required=True)
    ap.add_argument("--pages", type=int, nargs="*", help="only these page numbers, from 1")
    a = ap.parse_args(argv)
    import vector_type

    out = Path(a.output)
    out.mkdir(parents=True)
    folder = Path(a.english)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGES)
    english = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths]
    found = transplant.EnglishWords(paths).result()
    if found is None:
        sys.exit("English OCR failed")
    words = [found.get(p, []) for p in paths]
    typesetter = vector_type.Typesetter(a.vector_fonts, a.type_model, series=a.series,
                                        inventory=a.font_inventory, device="cpu")
    sources, rows = [], []
    if a.source:
        files = sorted(p for p in Path(a.source).iterdir() if p.suffix.lower() in IMAGES)
        sources = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]
        read = transplant.EnglishWords(files, scale=1).result() or {}
        rows = [read.get(p, []) for p in files]
    reports = []
    for number, (name, data) in enumerate(load(a.chapter), 1):
        if a.pages and number not in a.pages:
            continue
        image, report = retype_page(typesetter, data, english, words, sources, rows)
        target = out / f"{number - 1:03}{'.png' if image is not None else Path(name).suffix}"
        if image is None:
            # Not one byte of an unchanged page may differ.
            target.write_bytes(data)
        elif not cv2.imwrite(str(target), image):
            sys.exit(f"could not write {target}")
        reports.append(dict(report, page=number, source=name, retyped=image is not None))
        print(f"page {number}: {report.get('typeset', 0)}/{report.get('lines', 0)}",
              report.get("skipped", ""), "rebuilt", report.get("rebuilt", 0), flush=True)
    (out / "retype.json").write_text(json.dumps(reports, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
