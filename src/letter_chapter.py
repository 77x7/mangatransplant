"""Everything in one command, for any series: choose the edition, find the fonts, letter the chapter, check it.

letter_chapter.py ENGLISH OUT --series NAME --fonts LIBRARY fr=DIR th=DIR ...

LIBRARY is a folder prepared by font_library.py. What is found out about a series is kept below LIBRARY/series
and used for its next chapters. OUT receives pages/, chapter.json and gate.png with every doubtful spot.

Exit codes: 0 lettered, 3 nothing to gain or no fitting font (chapter.json says which), 4 too many bad pages.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

import edition_choice
import final_check
import series_fonts
import transplant
from vector_type import series_key

SRC = Path(__file__).resolve().parent
ENGLISH_PAGES = 2  # So many pages may stay English before the chapter counts as failed.
RESERVE = 2.5  # GB which are left to other programs.


def free_memory():
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 2**20
    except (OSError, StopIteration):
        return 8.0


def workers(first, each, most):
    """How many pages fit into the free memory at once."""
    return max(1, min(most, 1 + int((free_memory() - RESERVE - first) / each)))


def write(path, data):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    part.replace(path)


def fonts_of(series, english, library):
    """What series_fonts found for this series, from an earlier chapter or now."""
    folder = Path(library) / "series" / series_key(series)
    note = folder / "fonts.json"
    if note.exists():
        found = json.loads(note.read_text())
        if found["main"] and "explained" in found and all(Path(p).exists() for p in found["files"].values()):
            pages = transplant.list_pages(english)
            series_fonts.load(pages)
            if len(series_fonts._lines) < 12 or series_fonts.explained(found["faces"]) > found["explained"] - .12:
                return found
            print("the known fonts do not explain this chapter, looking for more", flush=True)
            before = found["dialogue"]
            found = series_fonts.more_voices(found, series_fonts.search(pages, library))
            if found["dialogue"] != before:
                found["files"] = series_fonts.prepare(found, library, folder, series, train=False)
                write(note, found)
            return found
    folder.mkdir(parents=True, exist_ok=True)
    found = series_fonts.search(transplant.list_pages(english), library)
    if found["main"]:
        found["files"] = series_fonts.prepare(found, library, folder, series)
    write(note, found)
    return found


def apart(work, *args):
    """The result of work(*args) from a process of its own, which gives its memory back at the end."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(work, *args).result()


def run(command, log, accept=(0,)):
    env = dict(os.environ, PYTHONPATH=str(SRC), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               OPENCV_FOR_THREADS_NUM="1", MT_PAGE_WORKERS="1", MALLOC_ARENA_MAX="2")
    with log.open("a") as stream:
        code = subprocess.run([sys.executable, "-u", *map(str, command)], env=env, stdout=stream,
                              stderr=subprocess.STDOUT).returncode
    if code not in accept:
        raise RuntimeError(f"{Path(command[0]).name} failed with {code}, see {log}")
    return code


def keep_english(english, page, target):
    """The English original in place of a page which came out badly, both halves of it for a double page."""
    paths = transplant.list_pages(english)
    halves = [transplant.read(paths[i]) for i in reversed(page["english"])]  # Read from right to left.
    height = max(h.shape[0] for h in halves)
    halves = [h if h.shape[0] == height else cv2.resize(h, (round(h.shape[1] * height / h.shape[0]), height),
                                                        interpolation=cv2.INTER_CUBIC) for h in halves]
    transplant.write_page(target, np.hstack(halves))


def letter(english, source, lang, donors, fonts, series, out, log):
    """Both passes and the check. Returns the score of each faulty page, from 1."""
    base, pages, gate = out / "first-pass", out / "pages", out / "gate.json"
    extra = [k for d in donors for k in ("--donor", d)]
    run([SRC / "transplant.py", english, source, base, "--verify", "--strict-chapter", "--keep-scan", "--resume",
         "--src-lang", lang, "--workers", workers(5.5, 1.0, 5), *extra], log, accept=(0, 1))
    report = base / "verification.json"
    if not report.exists() or json.loads(report.read_text()).get("remaining") is None:
        raise RuntimeError(f"the first pass did not finish, see {log}")
    data = json.loads(report.read_text())
    for page in data["pages"]:  # What the first pass withheld gets its chance in the second one.
        if page.get("review_file"):
            shutil.copy2(base / page["review_file"], base / f"{page['first_output']:03}.png")
    for old in pages.glob("*.rejected"):  # An earlier run put the English page there.
        old.replace(old.with_suffix(".png"))
    files = fonts["files"]
    run([SRC / "retype.py", english, base, pages, "--source", source, "--resume", "--workers", workers(1.9, 1.2, 7),
         "--series", series, "--vector-fonts", files["vector_fonts"], "--type-model", files["type_model"],
         "--font-inventory", files["inventory"], *extra], log)
    gate.unlink(missing_ok=True)
    run([SRC / "page_gate.py", english, source, base, pages, gate, "--workers", workers(1.2, .7, 8), *extra],
        log, accept=(0, 3))
    found = [f for f in json.loads(gate.read_text()) if final_check.blocking(f)]
    scores = final_check.scores(found)
    for page in data["pages"]:
        if (page.get("reason") or page.get("failures")) and not final_check.judgeable(page):
            if page.get("reason") not in ("colour", "logo page"):
                scores[page["first_output"] + 1] = 100
    bad = {n for n, score in scores.items() if score >= final_check.UNUSABLE}
    for page in data["pages"]:
        if page["first_output"] + 1 in bad:
            target = pages / f"{page['first_output']:03}.png"
            target.replace(target.with_suffix(".rejected"))
            keep_english(english, page, target)
    return scores, found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("english")
    ap.add_argument("out")
    ap.add_argument("editions", nargs="+", metavar="LANGUAGE=FOLDER")
    ap.add_argument("--series", required=True)
    ap.add_argument("--fonts", required=True, metavar="LIBRARY")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    editions = edition_choice.parse(a.editions)
    begun, times, note = time.monotonic(), {}, out / "chapter.json"

    def tell(**facts):
        note.write_text(json.dumps(facts | dict(seconds=times), indent=1, ensure_ascii=False) + "\n")

    def lap(name):
        times[name] = round(time.monotonic() - begun - sum(times.values()))

    table = apart(edition_choice.measure, a.english, editions)
    choice = edition_choice.choose(table) | dict(editions=table)
    lap("edition")
    if not choice["source"]:
        tell(result="English stays", reason=choice["reason"], edition=choice)
        print("English stays:", choice["reason"])
        return 3
    print(f"edition: {choice['source']}, {choice['gain']} times the detail; borrowing from "
          f"{', '.join(choice['donors']) or 'none'}", flush=True)
    fonts = apart(fonts_of, a.series, a.english, a.fonts)
    lap("fonts")
    if not fonts["main"]:
        tell(result="English stays", reason=fonts["reason"], edition=choice, fonts=fonts)
        print("English stays:", fonts["reason"])
        return 3
    print(f"fonts: {', '.join(dict.fromkeys([fonts['main'], *fonts['dialogue']]))}", flush=True)
    scores, found = letter(a.english, editions[choice["source"]], choice["source"],
                           [editions[k] for k in choice["donors"]], fonts, a.series, out, out / "log.txt")
    lap("lettering")
    bad = {n: s for n, s in scores.items() if s >= final_check.UNUSABLE}
    tell(result="held" if len(bad) > ENGLISH_PAGES else "lettered", scores=scores, english_pages=sorted(bad),
         edition=choice, fonts=fonts)
    print(f"{'held' if len(bad) > ENGLISH_PAGES else 'lettered'}: {len(scores)} pages with a fault, "
          f"{len(bad)} unusable; {sum(times.values())} s", flush=True)
    return 4 if len(bad) > ENGLISH_PAGES else 0


if __name__ == "__main__":
    sys.exit(main())
