#!/usr/bin/env python3
"""Pack the finished pages of a chapter into a CBZ: pack_cbz.py PAGES chapter.cbz"""
import argparse
import tempfile
import zipfile
from pathlib import Path

import cv2

import transplant as T


def pack_cbz(pages_dir, cbz, quality=None, plan=None):
    """Archive the current render only. English copies always stay lossless."""
    pages = ([pages_dir / f"{i:03d}.png" for i in range(len(plan))] if plan is not None
             else sorted(pages_dir.glob("[0-9][0-9][0-9].png")))
    if not pages:
        raise ValueError("no pages to archive")
    with tempfile.TemporaryDirectory(dir=cbz.parent) as temp:
        tmp = Path(temp) / cbz.name
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for i, p in enumerate(pages):
                if quality is None or (plan is not None and plan[i][1] is None):
                    z.write(p, p.name)
                else:
                    ok, buf = cv2.imencode(".jpg", T.read(p), [cv2.IMWRITE_JPEG_QUALITY, quality])
                    if not ok:
                        raise OSError(f"cannot encode {p}")
                    z.writestr(f"{p.stem}.jpg", buf.tobytes())
        tmp.replace(cbz)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pages", type=Path, help="folder with 000.png, 001.png, ...")
    ap.add_argument("cbz", type=Path)
    a = ap.parse_args()
    pack_cbz(a.pages, a.cbz.resolve())
