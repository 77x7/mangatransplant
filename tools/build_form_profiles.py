"""Compile per-series lettering preferences from the font audit without storing dialogue."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / 'src'))
from vector_type import series_key


def compile_profiles(votes, faces):
    groups = defaultdict(Counter)
    for row in votes:
        text = row["text"]
        pos = [i for i, c in enumerate(text) if c != " "][int(row["pos"])]
        char = text[pos]
        # Native ligatures decide double forms. I has a separate grammatical role.
        if (
            char == "I"
            or (pos and text[pos - 1] == char)
            or text[pos + 1 : pos + 2] == char
        ):
            continue
        face = faces[int(row["face"])]
        if face["style"] != row["style"]:
            raise ValueError("Use the original audit inventory")
        groups[series_key(row["title"]), face["sha256"]][
            "alternate" if float(row["delta"]) > 0 else "default"
        ] += 1
    result = {}
    for (key, digest), counts in sorted(groups.items()):
        preferred, support = counts.most_common(1)[0]
        if counts.total() >= 20 and support >= 0.70 * counts.total():
            result.setdefault(key, {})[digest] = {
                "form": preferred,
                "votes": counts.total(),
                "support": support,
            }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("library", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    inventory = json.loads((args.library / "inventory.json").read_text())
    with (args.library / "usage/form_votes.csv").open() as f:
        profiles = compile_profiles(csv.DictReader(f), inventory["faces"])
    args.output.write_text(json.dumps(profiles, indent=2) + "\n")
