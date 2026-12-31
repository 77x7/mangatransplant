"""Find the fonts of voices which a series did not have before, from the lines no known font could set.

new_voices.py ENGLISH FINISHED INVENTORY --series NAME

FINISHED has the reports of retype.py. The fonts are looked for among all of the library the inventory lies in, and
kept in voices-SERIES.json beside it, so that later chapters know them. Prints the families it found.
"""

import argparse
import json
import sys
from pathlib import Path

import block_type
import series_fonts
import transplant
from vector_type import series_key

LETTERS = 14  # A voice needs this many, or a few short words fit any font.
SURE = 0.96  # Agreement which its lines have to reach.
MOST = 24  # Lines looked at, the longest first.


def kept(catalog, series):
    return Path(catalog).resolve().with_name(f"voices-{series_key(series)}.json")


def known(catalog, series):
    """What earlier chapters found: dict(faces=[...], dialogue=[...]) as in an inventory."""
    path = kept(catalog, series)
    return json.loads(path.read_text()) if path.is_file() else dict(faces=[], dialogue=[])


def unset(finished):
    """The lines which are still a picture, as {index of the English page: their texts}."""
    result = {}
    for report in json.loads((Path(finished) / "retype.json").read_text()):
        texts = {block_type.clean_text(r["text"]) for r in report.get("records", []) if not r["accepted"]}
        for i in report.get("english", ()):
            result.setdefault(i, set()).update(texts)
    return result


def look(english, finished, catalog, series, workers=4):
    """Returns the new families, and remembers them."""
    catalog = Path(catalog).resolve()
    if not (catalog.parent / "fonts").is_dir():
        return []
    paths, missing = transplant.list_pages(english), unset(finished)
    if sum(sum(map(str.isalpha, t)) for texts in missing.values() for t in texts) < LETTERS:
        return []
    lines = [r for r in series_fonts.sample(paths, transplant.EnglishWords(paths).result() or {}, 400, 3, wanted=missing)
             if r["text"] in missing.get(r["page"], ())]
    lines = sorted(lines, key=lambda r: -r["letters"])[:MOST]
    if sum(r["letters"] for r in lines) < LETTERS or len(lines) < 2:
        return []
    inventory, before = json.loads(catalog.read_text()), known(catalog, series)
    families = {*inventory.get("dialogue", {}).get(series_key(series), ()), *before["dialogue"]}
    ours = [str(catalog.parent / f["path"]) for f in [*inventory["faces"], *before["faces"]] if f["family"] in families]
    found = series_fonts.voices_among(lines, ours, dict(series_fonts.faces_of(catalog.parent)), workers, SURE)
    designs = {series_fonts.plain(f) for f in families}
    found = {f: faces for f, faces in found.items() if series_fonts.plain(f) not in designs}
    if found:
        before = known(catalog, series)  # Another chapter may have added some meanwhile.
        found = {f: faces for f, faces in found.items() if f not in before["dialogue"]} or found
        for family, faces in found.items():
            if family in before["dialogue"]:
                continue
            before["dialogue"].append(family)
            for path, _ in faces:
                about = series_fonts.describe(path)
                before["faces"].append(dict(about, path=str(Path(path).resolve().relative_to(catalog.parent))))
        part = kept(catalog, series).with_suffix(".part")
        part.write_text(json.dumps(before, indent=1) + "\n")
        part.replace(kept(catalog, series))
    return list(found)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("english", "finished", "inventory"):
        ap.add_argument(name)
    ap.add_argument("--series", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    print(json.dumps(look(a.english, a.finished, a.inventory, a.series, a.workers), ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
