"""Find the fonts of a series among the local ones from its English pages, and prepare them for retype.py.

series_fonts.py ENGLISH LIBRARY OUT --series NAME

LIBRARY has the fonts below fonts/ and an inventory.json from font_library.py. OUT receives the archive of
the main font, its style model and fonts.json, which tells how sure the choice is. The library receives an
inventory for the series.
"""

import argparse
import gc
import hashlib
import json
import multiprocessing
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import block_type
import label_type
import transplant
from font_library import IMPORT_ERRORS, inspect_face
from vector_type import Fonts, Typesetter, series_key

HEIGHT = 2100
LINES = 36  # The longest clear lines of the chapter which have a say.
SCOUTS = 8  # So many of them look at every font there is.
GLANCED = 600  # The faces which look most alike are then fitted to the scouts. The right one can come 300th.
ROUGH = 40  # So many of those are compared on all lines.
SURE = .945  # A line this well fitted by rigid letters is set in that font.
LEAD = .008  # Closer than this, two fonts are the same for a line.
LEADING = .3  # The main font must explain this share of the lines,
SHARE = .55  # and all fonts of the series together this one.
STRANGE = 24  # So many lines which the main font does not fit are searched for other voices,
KEPT = 30  # each with this many fonts of its own from the glance,
CLOSE = 6  # of which so many are compared closely.
VOICE = 14  # Letters which a voice needs in all, as a short line fits many fonts by chance.
STYLES = ("Regular", "Italic", "Bold Italic")

_lines = []
_begun = time.monotonic()


def style_of(name):
    """Regular, Italic, Bold or Bold Italic, from the many names foundries use."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()
    bold = bool(re.search(r"bold|heavy|black|\bbd|\bbi\b", words))
    slanted = bool(re.search(r"ital|obli|slant|\bbi\b", words))
    return " ".join(w for w, on in (("Bold", bold), ("Italic", slanted)) if on) or "Regular"


def plain(family):
    """The name of the design: CC Wild Words and CCWildWords are two cuts of one."""
    return re.sub(r"^cc|[^a-z0-9]", "", family.lower())


def faces_of(library):
    """Every font file below fonts/, once: path, family and style."""
    cache_path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mangatransplant" / "font_hashes.json"
    try:
        cached = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    except (OSError, ValueError):
        cached = {}
    dirty = False
    result, seen = [], set()
    for path in sorted((Path(library) / "fonts").rglob("*")):
        if path.suffix.lower() not in (".ttf", ".otf"):
            continue
        st = path.stat()
        if st.st_size > 4_000_000:
            continue
        key = str(path)
        entry = cached.get(key)
        if entry and entry[0] == st.st_mtime_ns and entry[1] == st.st_size:
            digest = entry[2]
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            cached[key] = [st.st_mtime_ns, st.st_size, digest]
            dirty = True
        if digest not in seen:
            seen.add(digest)
            result.append((key, digest))
    if dirty:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            part = cache_path.with_suffix(f".{os.getpid()}.part")
            part.write_text(json.dumps(cached))
            part.replace(cache_path)
        except OSError:
            pass
    return result


def sample(paths, words, count=LINES, least=7, wanted=None):
    """The lines which say most about the font: long, level, in capitals and made of known words."""
    vocabulary = block_type.vocabulary()
    rows = []
    for number, path in enumerate(paths):
        found = words.get(path, [])
        if not found:
            continue
        keep_texts = None if wanted is None else wanted.get(number)
        if wanted is not None and not keep_texts:
            continue
        page = cv2.cvtColor(transplant.read(path), cv2.COLOR_BGR2GRAY)
        scale = HEIGHT / page.shape[0]
        if scale > 1.05:
            page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            scale = 1.0
        seen_places = []
        for r in found:
            text = block_type.clean_text(r["text"])
            letters = sum(c.isalpha() for c in text)
            tokens = re.findall(r"[A-Z]+", text.replace("'", ""))
            tilted = abs(np.degrees(r.get("r", 0))) > 2
            if (letters < least or text.upper() != text or tilted and least >= 7 or not re.fullmatch(r"[A-Z ,.!?'-]+", text)
                    or sum(t.lower() in vocabulary for t in tokens) < .7 * len(tokens)):
                continue
            x, y, w, h = (r[k] * scale for k in "xywh")
            if not 14 <= h <= 88:
                continue
            place = np.array([x, y])
            if any(abs(p - place).max() < h for p in seen_places):
                continue  # Read twice.
            m = round(.45 * h)
            left, top = max(0, round(x) - m), max(0, round(y) - m)
            guide = page[top:round(y + h) + m, left:round(x + w) + m]
            poly = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) - (left, top)
            if tilted:  # Names of effects. Turned level they can be compared like any line.
                corners = cv2.boxPoints(((x + w / 2, y + h / 2), (w, h), float(np.degrees(r["r"]))))
                m = round(max(w, h))
                left, top = max(0, round(x) - m), max(0, round(y) - m)
                guide, poly, h, _ = label_type.level(page[top : round(y + h) + m, left : round(x + w) + m], corners - (left, top))
            box = block_type.ink_box(guide, poly, h)
            if box is None or box[3] - box[1] < 9 or (guide > 200).mean() < .4:
                continue
            seen_places.append(place)
            if keep_texts is not None and text not in keep_texts:
                continue
            rows.append(dict(page=number, place=place, text=text, guide=guide, poly=poly, box=box, letters=letters,
                             size=float(box[3] - box[1]), target=block_type.lettering_only(guide, poly)))
    # Every page has its turn, longest line first, so that one talkative page does not decide alone.
    by_page = defaultdict(list)
    for r in sorted(rows, key=lambda r: -min(r["letters"], 16) * min(r["size"], 26)):
        by_page[r["page"]].append(r)
    turns = [r for k in range(max(map(len, by_page.values()), default=0))
             for rs in by_page.values() for r in rs[k:k + 1]]
    return turns[:count]


def fits(job):
    """How well each line is set in one face, without bending any letter. None where it cannot be."""
    if len(job) == 4:
        path, indices, how, digest = job
    else:
        path, indices, how = job
        digest = None
    patient = how == "all"
    scores = [None] * len(indices)
    fonts = f = None
    try:
        fonts = Fonts(path, digest=digest)
        for n, i in enumerate(indices):
            r = _lines[i]
            if how == "glance":
                scores[n] = block_type.glance(fonts, 0, r["text"], r["guide"], r["box"], r["target"],
                                              prepared_level=r.get("level"))
                continue
            f = block_type.fit_line(fonts, 0, r["text"], r["guide"], r["box"], r["target"],
                                    scale=2 if patient else 1, rounds=2 if patient else 1,
                                    span=block_type.poly_span(r["poly"]))
            # A bold drawn thinner fits a regular line as well, so changing the weight costs something.
            scores[n] = round(float(block_type.as_drawn(f[0], f[2])), 4) if f else None
            if how == "scout" and n == 2 and max(s or 0 for s in scores[:3]) < .7:
                break  # Not even alike.
    except Exception:  # Broken fonts raise all kinds of errors.
        pass
    finally:
        # Clear caches without forcing cyclic GC on every font: Fonts has no reference cycles.
        if fonts is not None:
            fonts.clear_caches()
        for cached in (block_type.outline, block_type.plain_i, block_type.second_capitals,
                       block_type.shaped_parts, block_type.contextual, block_type._cap_height,
                       block_type._char_island):
            cached.cache_clear()
        block_type._WORD_CACHE.clear()
        block_type._DT_CACHE.clear()
        fonts = f = None
    return path, scores


def note(*words):
    print(f"{time.monotonic() - _begun:.0f} s", *words, file=sys.stderr, flush=True)


def _table_on(pool, paths, indices, how, workers, digests=None):
    if len(paths) >= 8 * workers:
        jobs = [(p, indices, how, digests.get(p) if digests else None) for p in paths]
        return dict(pool.map(fits, jobs, chunksize=4))
    # Few fonts and many lines: the lines are shared out.
    size = max(3, min(24, len(indices) // workers + 1))
    jobs = [(p, indices[k:k + size], how, digests.get(p) if digests else None)
            for p in paths for k in range(0, len(indices), size)]
    result = defaultdict(list)
    for path, scores in pool.map(fits, jobs):
        result[path] += scores
    return dict(result)


def table(paths, indices, how, workers, *, pool=None, digests=None):
    if how == "glance":
        for i in indices:
            r = _lines[i]
            if "level" not in r:
                r["level"] = block_type._glance_level(r["box"], r["target"])
    if pool is not None:
        return _table_on(pool, paths, indices, how, workers, digests=digests)
    context = multiprocessing.get_context("fork")
    # What is loaded already stays. Looking through all of it again after every font took half of the time.
    with ProcessPoolExecutor(workers, mp_context=context, initializer=gc.freeze) as own_pool:
        return _table_on(own_pool, paths, indices, how, workers, digests=digests)


def describe(path):
    try:
        return inspect_face(Path(path).read_bytes())
    except IMPORT_ERRORS:
        return None


def family_of(path):
    """Only the name, which is much quicker than describe."""
    import vector_type
    try:
        p = Path(path)
        digest, _ = vector_type._file_sha256(p)
        cached = vector_type._facts_cached(digest)
        if cached and "family" in cached:
            return cached["family"]
    except OSError:
        pass
    from fontTools.ttLib import TTFont

    try:
        with TTFont(path, lazy=True) as font:
            return font["name"].getBestFamilyName()
    except IMPORT_ERRORS:
        return None


def families(scores, info):
    """Per family, the best score of any of its faces for each line."""
    result = {}
    for path, values in scores.items():
        row = result.setdefault(info[path]["family"], [0.0] * len(values))
        for i, v in enumerate(values):
            row[i] = max(row[i], v or 0)
    return result


def voices_beside(main, top, cut, letters=None, sure=SURE):
    """Further fonts with lines of their own beside the main design, and the lines which nobody fits.

    top has the scores of each design for each line, cut names the best family of a design for some lines.
    """
    count = len(top[main])
    best = [max(r[i] for r in top.values()) for i in range(count)]
    wins = lambda d, i: top[d][i] >= sure and top[d][i] >= best[i] - LEAD and top[d][i] >= top[main][i] + 2 * LEAD
    voices, left = [], [i for i in range(count) if top[main][i] < SURE]
    refused = set()
    while left and len(refused) < len(top):
        design = max((d for d in top if d not in refused),
                     key=lambda d: (sum(wins(d, i) for i in left), np.mean([top[d][i] for i in left])))
        mine = [i for i in left if wins(design, i)]
        # One line may fit a strange font by chance.
        if len(mine) < 2:
            break
        if letters and sum(letters[i] for i in mine) < VOICE:
            refused.add(design)
            continue
        voices.append(cut(design, mine))
        left = [i for i in left if i not in mine]
    return voices, left


def decide(rows):
    """The main family, further ones with lines of their own, and the lines which nobody fits.

    rows has a list of scores for each family, one for each line. Two cuts of one design fit the same lines
    almost equally, so the designs are compared first, and then the cuts of each.
    """
    count = len(next(iter(rows.values()), []))
    if not count:
        return None, [], []
    designs = defaultdict(list)
    for family in rows:
        designs[plain(family)].append(family)
    top = {d: [max(rows[f][i] for f in cuts) for i in range(count)] for d, cuts in designs.items()}
    best = [max(r[i] for r in top.values()) for i in range(count)]
    wins = lambda d, i: top[d][i] >= SURE and top[d][i] >= best[i] - LEAD
    cut = lambda d, lines: max(designs[d], key=lambda f: float(np.mean([rows[f][i] for i in lines])))
    support = {d: [i for i in range(count) if wins(d, i)] for d in top}
    main = max(top, key=lambda d: (len(support[d]), np.mean(top[d])))
    nobody = [i for i in range(count) if best[i] < SURE]
    if len(support[main]) < LEADING * count:
        return None, [], nobody
    voices, left = voices_beside(main, top, cut)
    if count - len(left) < SHARE * count:
        return None, [], nobody
    return cut(main, support[main]), voices, left


def trio(faces):
    """An upright, an italic and a bold italic face of one family, or None.

    faces are pairs of a path and its style. Many comics families have a slanted regular and no plain bold.
    """
    have = {}
    for path, style in faces:
        have.setdefault(style, path)
    if "Regular" in have and "Italic" in have and "Bold Italic" in have:
        return [have[s] for s in STYLES]
    return None


def pack(paths, info, target):
    """An archive with the three faces under the plain style names Fonts expects."""
    from io import BytesIO

    from fontTools.ttLib import TTFont

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path, style in zip(paths, STYLES):
            data = Path(path).read_bytes()
            with TTFont(BytesIO(data), recalcTimestamp=False) as font:
                names = font["name"]
                if names.getBestSubFamilyName() != style or names.getBestFamilyName() != info[path]["family"]:
                    for record in (16, 17, 21, 22):
                        names.removeNames(nameID=record)
                    names.setName(info[path]["family"], 1, 3, 1, 0x409)
                    names.setName(style, 2, 3, 1, 0x409)
                    names.removeNames(nameID=1, platformID=1)
                    names.removeNames(nameID=2, platformID=1)
                    out = BytesIO()
                    font.save(out)
                    data = out.getvalue()
            entry = zipfile.ZipInfo(f"{style}{Path(path).suffix.lower()}")  # A fixed date: same fonts, same file.
            z.writestr(entry, data)


def load(paths):
    """Take the lines of this chapter as the ones to explain."""
    global _lines
    if not (words := transplant.EnglishWords(paths).result()):
        raise RuntimeError("OCR unavailable")
    cv2.setNumThreads(1)
    _lines = sample(paths, words)


def explained(faces, workers=None):
    """The share of the loaded lines which these faces fit."""
    paths = list(dict.fromkeys(p for members in faces.values() for p, _ in members))
    scores = table(paths, list(range(len(_lines))), "all", workers or min(5, os.cpu_count() or 1))
    return float(np.mean([max(s[i] or 0 for s in scores.values()) >= SURE for i in range(len(_lines))]))


def more_voices(known, found):
    """What an earlier chapter told about a series together with what this one tells.

    The main font stays, so that chapters look alike. Its style model fits no other one.
    """
    if not found["main"]:
        return known
    merged = dict(known, faces=known["faces"] | found["faces"], hashes=known["hashes"] | found["hashes"])
    mine = {plain(f) for f in [known["base"], known["main"], *known["dialogue"]]}
    merged["dialogue"] = known["dialogue"] + [f for f in [found["main"], *found["dialogue"]] if plain(f) not in mine]
    return merged


def strangers(paths, known, files, workers):
    """Voices which only have short lines, such as a villain with a font of his own.

    known are the faces of the main font. The lines they do not fit look at every font there is, each
    for itself, as a font which suits one voice suits no other. Returns family: [(path, style)].
    """
    return voices_among(sample(paths, transplant.EnglishWords(paths).result(), 200, 4), known, files, workers)


def voices_among(lines, known, files, workers, sure=SURE):
    """The same among these lines."""
    global _lines
    before, _lines = _lines, lines
    try:
        ours = table(known, list(range(len(_lines))), "all", workers)
        own = [max((s[i] or 0 for s in ours.values()), default=0) for i in range(len(_lines))]
        # Large and long lines tell most.
        odd = sorted((i for i, v in enumerate(own) if v < SURE - .015),
                     key=lambda i: -_lines[i]["letters"] * min(_lines[i]["size"], 40))
        _lines, own = [_lines[i] for i in odd[:STRANGE]], [own[i] for i in odd[:STRANGE]]
        note(len(odd), "lines in another font, or unclear")
        if len(_lines) < 2:
            return {}
        everyone = list(range(len(_lines)))
        for i in everyone:
            r = _lines[i]
            if "level" not in r:
                r["level"] = block_type._glance_level(r["box"], r["target"])

        def leaders(scores, count):
            return list(dict.fromkeys(p for i in everyone for p in sorted(scores, key=lambda p: -(scores[p][i] or 0))[:count]))

        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(workers, mp_context=context, initializer=gc.freeze) as pool:
            seen = table(files, everyone, "glance", workers, pool=pool, digests=files)
            first = table(leaders(seen, KEPT), everyone, "each", workers, pool=pool, digests=files)  # One line in a voice is enough to stay.
            info = {p: d for p in leaders(first, CLOSE) if (d := describe(p)) and d["uppercase"]}
            note(len(info), "compared on", len(_lines), "of them")
            rows = families(table(info, everyone, "all", workers, pool=pool, digests=files), info)
        designs = defaultdict(list)
        for family in rows:
            designs[plain(family)].append(family)
        top = {d: [max(rows[f][i] for f in cuts) for i in everyone] for d, cuts in designs.items()}
        top["(main)"] = own
        cut = lambda d, lines: max(designs[d], key=lambda f: float(np.mean([rows[f][i] for i in lines])))
        voices, _ = voices_beside("(main)", top, cut, [r["letters"] for r in _lines], sure)
        note("voices:", ", ".join(voices) or "none")
        # All cuts of a voice take part, for its bold and italic words.
        siblings = defaultdict(dict)
        names = {plain(v): v for v in voices}
        for path in files:
            if (family := family_of(path)) and plain(family) in names and (d := describe(path)) and d["family"] in voices:
                siblings[d["family"]].setdefault(style_of(d["style"]), path)
        return {f: [(p, style) for style, p in found.items()] for f, found in siblings.items()}
    finally:
        _lines = before


def search(paths, library, workers=None):
    """Everything known about the fonts of these English pages."""
    workers = workers or min(5, os.cpu_count() or 1)
    load(paths)
    if len(_lines) < 12:
        return dict(main=None, reason=f"only {len(_lines)} clear lines", lines=len(_lines))
    files = dict(faces_of(library))
    scouts = list(range(min(SCOUTS, len(_lines))))
    # Judged by its better half: a chapter mixes italics, shouts and other voices.
    half = lambda s: float(np.mean(sorted((v or 0 for v in s), reverse=True)[:max(1, len(s) // 2)]))
    seen = table(files, scouts, "glance", workers)
    note(len(files), "fonts glanced at")
    first = table(sorted(seen, key=lambda p: -half(seen[p]))[:GLANCED], scouts, "scout", workers)
    note(len(first), "tried")
    order = sorted(first, key=lambda p: -half(first[p])) + sorted(set(files) - set(first))
    info = {}
    for path in order[:ROUGH * 2]:
        if (found := describe(path)) and found["uppercase"]:
            info[path] = found
        if len(info) == ROUGH:
            break
    # The siblings of the best ones belong to the comparison even if no scout was set in them,
    # and so do other cuts of the same design, which differ by a hair.
    top = {plain(f) for f in list(dict.fromkeys(i["family"] for i in info.values()))[:8]}
    for path in order:
        if path not in info and plain(family_of(path) or "") in top and (found := describe(path)) and found["uppercase"]:
            info[path] = found
    note(len(info), "compared on", len(_lines), "lines")
    second = table(info, list(range(len(_lines))), "all", workers)
    rows = families(second, info)
    main, used, left = decide(rows)
    ranking = sorted(((round(float(np.mean(v)), 4), f) for f, v in rows.items()), reverse=True)[:8]
    result = dict(main=main, dialogue=used, lines=len(_lines), ranking=ranking,
                  scores=[dict(page=r["page"] + 1, text=r["text"], size=round(r["size"]), best=sorted(
                      ((v[i], f) for f, v in rows.items()), reverse=True)[:4]) for i, r in enumerate(_lines)],
                  unexplained=[dict(page=_lines[i]["page"] + 1, text=_lines[i]["text"],
                                    best=max((r[i], f) for f, r in rows.items())) for i in left],
                  reason="" if main else "no local font fits enough lines")
    if main:
        result["fits"] = round(sum(v >= SURE for v in rows[main]) / len(_lines), 3)
        result["score"] = round(float(np.median(rows[main])), 4)
        faces = {f: [(p, style_of(i["style"])) for p, i in info.items() if i["family"] == f]
                 for f in {i["family"] for i in info.values()}}
        base = main if trio(faces[main]) else None
        if base is None:
            # The lettering needs three styles to start from. The right font then joins as a second voice.
            whole = [f for _, f in sorted(((np.mean(v), f) for f, v in rows.items()), reverse=True) if trio(faces[f])]
            base = whole[0] if whole else None
        result["explained"] = round(1 - len(left) / len(_lines), 3)
        extra = strangers(paths, [p for p, _ in faces[main]], files, workers)
        for family in extra:
            if plain(family) not in {plain(f) for f in (main, *used)}:
                used.append(family)
            faces.setdefault(family, extra[family])
        result.update(base=base, faces={f: faces[f] for f in dict.fromkeys([main, *used, *([base] if base else [])])},
                      hashes={p: files[p] for f in faces for p, _ in faces[f]},
                      usage=dict(Counter(info[max(second, key=lambda p: second[p][i] or 0)]["style"]
                                         for i in range(len(_lines)))))
        if base is None:
            result.update(main=None, reason="no fitting font has regular, italic and bold italic faces")
    return result


def prepare(found, library, out, series, train=True):
    """Write the files retype.py needs. The inventory goes to the library, the rest to out."""
    out, library = Path(out), Path(library).resolve()
    info = {p: describe(p) for faces in found["faces"].values() for p, _ in faces}
    if train:  # The model only fits the very archive it was trained with.
        pack(trio(found["faces"][found["base"]]), info, out / "fonts.zip")
    inventory = json.loads((library / "inventory.json").read_text())
    have = {f["sha256"] for f in inventory["faces"]}
    for path, about in info.items():
        if about["sha256"] not in have:
            inventory["faces"].append(dict(about, path=str(Path(path).resolve().relative_to(library))))
            have.add(about["sha256"])
    voices = list(dict.fromkeys([found["base"], found["main"], *found["dialogue"]]))
    key = series_key(series)
    inventory.setdefault("dialogue", {})[key] = voices
    catalog = library / f"inventory-{key}.json"  # Its paths start at the folder it lies in.
    catalog.write_text(json.dumps(inventory, indent=1) + "\n")
    if train:
        sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "tools"))
        from train_vector_type import train as learn

        learn(out / "fonts.zip", out / "style.pt")
        Typesetter(out / "fonts.zip", out / "style.pt", "cpu", series=series, inventory=catalog)  # Fails now or never.
    return dict(vector_fonts=str(out / "fonts.zip"), type_model=str(out / "style.pt"), inventory=str(catalog))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("english")
    ap.add_argument("library")
    ap.add_argument("out")
    ap.add_argument("--series", required=True)
    ap.add_argument("--search-only", action="store_true", help="only name the fonts")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    found = search(transplant.list_pages(a.english), a.library)
    if found["main"] and not a.search_only:
        found["files"] = prepare(found, a.library, out, a.series)
    (out / "fonts.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in found.items() if k not in ("hashes", "faces", "scores")}, indent=1, ensure_ascii=False))
    return 0 if found["main"] else 3


if __name__ == "__main__":
    sys.exit(main())
