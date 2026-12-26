"""Build a local font inventory and optionally fetch public manga font archives."""

import argparse
import hashlib
import json
import zipfile
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from fontTools.ttLib import TTFont, TTLibError
from PIL import ImageFont

from vector_type import with_capitals

DOWNLOADS = {
    "anime-ace": "https://www.1001fonts.com/download/anime-ace.zip",
    "back-issues-bb": "https://www.1001fonts.com/download/back-issues-bb.zip",
    "brendohand": "https://www.1001fonts.com/download/brendohand.zip",
    "inhouseedition": "https://www.iconian.com/fonts2/inhouseedition.zip",
}
MAX_SIZE = 16000000
IMPORT_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    RuntimeError,
    TTLibError,
    zipfile.BadZipFile,
)


def read_faces(data):
    with zipfile.ZipFile(BytesIO(data)) as archive:
        members = [
            i
            for i in archive.infolist()
            if i.filename.lower().endswith((".ttf", ".otf"))
            and not i.filename.startswith("__MACOSX/")
        ]
        if not members or sum(i.file_size for i in members) > 64000000:
            raise ValueError("Missing fonts or oversized archive")
        for member in members:
            if member.file_size > 4000000:
                raise ValueError("Oversized font")
            yield member.filename, archive.read(member)


def inspect_face(data):
    digest = hashlib.sha256(data).hexdigest()
    data = with_capitals(data)
    with TTFont(BytesIO(data)) as face:
        names = face["name"]
        family = names.getBestFamilyName()
        style = names.getBestSubFamilyName()
        cmap = face.getBestCmap() or {}
        complete = all(ord(ch) in cmap for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    font = ImageFont.truetype(BytesIO(data), 48)
    if not font.getmask("NEED").getbbox():
        raise ValueError("Empty lettering")
    return {
        "family": family,
        "style": style,
        "uppercase": complete,
        "sha256": digest,
    }


def inventory(root, fetch=False):
    archives = root / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    failures = {}
    if fetch:
        for slug, url in DOWNLOADS.items():
            dest = archives / (slug + ".zip")
            if dest.exists():
                continue
            try:
                with urlopen(url, timeout=20) as response:
                    data = response.read(MAX_SIZE + 1)
                if len(data) > MAX_SIZE:
                    raise ValueError("Oversized download")
                for _, raw in read_faces(data):
                    inspect_face(raw)
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(dest)
            except IMPORT_ERRORS as e:
                failures[slug] = str(e)
    faces = []
    seen = set()
    for path in sorted(archives.iterdir()):
        if path.suffix.lower() not in {".zip", ".ttf", ".otf"}:
            continue
        try:
            if path.stem in {".", ".."}:
                raise ValueError("Invalid archive name")
            if path.stat().st_size > MAX_SIZE:
                raise ValueError("Oversized file")
            data = path.read_bytes()
            items = (
                read_faces(data)
                if path.suffix.lower() == ".zip"
                else [(path.name, data)]
            )
            for name, raw in items:
                info = inspect_face(raw)
                key = info["sha256"]
                if key in seen:
                    continue
                # Write by content hash, never by a member's untrusted path.
                target = root / "fonts" / path.stem / (key + Path(name).suffix.lower())
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists() or target.read_bytes() != raw:
                    target.write_bytes(raw)
                seen.add(key)
                faces.append(
                    {
                        **info,
                        "archive": path.name,
                        "member": name,
                        "path": str(target.relative_to(root)),
                    }
                )
        except IMPORT_ERRORS as e:
            failures[path.name] = str(e)
    report = {"faces": faces, "errors": failures}
    # The narration face is chosen by hand. Rebuilding must not forget it.
    try:
        previous = json.loads((root / "inventory.json").read_text())
    except (OSError, ValueError):
        previous = {}
    for key in ("captions", "dialogue"):
        if key in previous:
            report[key] = previous[key]
    (root / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing public archives only"
    )
    args = parser.parse_args()
    report = inventory(args.root, args.fetch)
    print(len(report["faces"]), "usable font files")
    if report["errors"]:
        raise SystemExit(report["errors"])
