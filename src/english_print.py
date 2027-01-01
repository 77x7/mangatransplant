"""The English scan enlarged to print: sharp lines and real dots, for whatever only English shows.

english_print.py PAGE... enlarges these pages into the cache, on the graphics card and one process at a time.

The scan has about half the lines of a print. A model trained on manga pages draws the missing half. It is not the
print itself, so other editions come first, but it fits between print, which the soft scan never does.
"""

import ctypes
import fcntl
import glob
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

MODEL = "4x_MangaJaNai_1200p_V1_ESRGAN_70k.pth"
CACHE = Path(os.environ.get("MT_ENLARGED_CACHE", Path.home() / ".cache/mangatransplant/enlarged"))
KEPT = 600  # Pages. A chapter has about 20, each of some megabytes.
IN_USE = 6 * 3600  # Seconds. What a job asked for so lately may still be read by it, however many there are.
HARD = 1.8
TALLEST = 1500  # A larger page is no scan which needs this.


def weights():
    """The model, if somebody put it there. It is part of a large archive, so it is not fetched on the quiet."""
    for folder in (Path.home() / ".cache/mangatransplant/models", Path.home() / ".cache/mangatransplant/models/mangajanai"):
        if (folder / MODEL).is_file():
            return folder / MODEL
    return None


def place(page):
    return CACHE / (hashlib.sha1(MODEL.encode() + str(page.shape).encode() + page.tobytes()).hexdigest() + ".png")


def _missing_paths(paths):
    wanted, missing = {}, []
    for p in paths:
        page = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if page is None or page.shape[0] > TALLEST:
            continue
        wanted[p] = place(page)
        try:
            os.utime(wanted[p])  # Another job clears away what was not used for the longest time.
        except FileNotFoundError:
            missing.append(p)
    return wanted, missing


def start_prepare(paths):
    """Launch a single background process to enlarge all missing pages, returning Popen or None.

    Skips spawning if another enlarger already holds the cache lock, and waits briefly for the
    child to acquire the lock so forked workers calling await_pages() never spawn a duplicate.
    """
    if weights() is None:
        return None
    _, missing = _missing_paths(paths)
    if not missing:
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / "lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        fcntl.flock(lock, fcntl.LOCK_UN)
    r_fd, w_fd = os.pipe()
    env = dict(os.environ, MT_ENLARGE_READY_FD=str(w_fd))
    proc = subprocess.Popen(
        [sys.executable, "-B", str(Path(__file__).resolve()), *map(str, missing)],
        stdout=subprocess.DEVNULL, stderr=(said := tempfile.TemporaryFile("w+")), text=True,
        env=env, pass_fds=(w_fd,),
    )
    proc.said = said  # A pipe nobody reads would stop it once full.
    os.close(w_fd)
    try:
        os.read(r_fd, 1)
    finally:
        os.close(r_fd)
    return proc


def prepare(paths):
    """Enlarge the pages which are not yet in the cache. Without a graphics card or model nothing happens."""
    if weights() is None:
        return
    wanted, missing = _missing_paths(paths)
    if missing:
        # In a process of its own, because a graphics card session cannot be split among workers.
        done = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), *map(str, missing)],
                              capture_output=True, text=True, check=False)
        if done.returncode:
            print("English is not enlarged:", (done.stderr.strip().splitlines() or ["unknown"])[-1][:200], flush=True)
    if lost := sum(not file.is_file() for file in wanted.values()):
        print(f"{lost} of {len(wanted)} English pages are not enlarged", flush=True)


_refused = []


def await_pages(pages):
    """Wait until these pages are enlarged, if somebody is at it, and see to it otherwise. pages: {path: its picture}."""
    missing = lambda: [p for p, page in pages.items() if page.shape[0] <= TALLEST and not place(page).is_file()]
    if weights() is None or not missing() or _refused:
        return
    while missing():
        try:
            with open(CACHE / "lock", "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except FileNotFoundError:
            break
        except BlockingIOError:
            time.sleep(0.3)
            continue
        break
    if missing():
        prepare(missing())
        if missing():
            _refused.append(True)  # It would fail for every other page as well.


def clear_old():
    """Remove what was not used for the longest time, but nothing a job may still need."""
    files = []
    for path in CACHE.glob("*.png"):
        try:
            files.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            continue
    for used, path in sorted(files, reverse=True)[KEPT:]:
        if time.time() - used > IN_USE:
            path.unlink(missing_ok=True)


def laid(pages, warp, shape):
    """The enlarged scan of these pages side by side on our page, or None if one is missing."""
    parts = []
    for page in pages:
        big = None
        if page.shape[0] <= TALLEST and (file := place(page)).is_file():
            big = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if big is None or big.shape[0] % page.shape[0]:
            return None
        parts.append(big)
    if len({p.shape[0] for p in parts}) != 1:
        return None
    big, times = np.hstack(parts), parts[0].shape[0] // pages[0].shape[0]
    scale = np.float64([[times, 0, (times - 1) / 2], [0, times, (times - 1) / 2], [0, 0, 1]])
    move = (scale @ np.vstack([warp, [0, 0, 1]]))[:2]
    step = np.sqrt(abs(np.linalg.det(move[:, :2])))  # So many of its pixels make one of ours.
    big = cv2.GaussianBlur(big, (0, 0), max(0.3, 0.35 * step))
    out = cv2.warpAffine(big, move, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    scan = cv2.warpAffine(np.hstack(pages), warp, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    return hardened(out, scan)


def hardened(image, scan):
    """Print is ink or paper, but making it smaller left grey rims around every dot.

    Without them a screen would look lighter or darker, so its dots grow or shrink until it is as grey as the scan.
    """
    tone = lambda a: cv2.GaussianBlur(a.astype("f"), (0, 0), 5)
    want, shift = tone(scan), np.zeros(image.shape, "f")
    for _ in range(8):
        out = np.clip((image + shift - 128) * HARD + 128, 0, 255)
        shift = np.clip(shift + 0.8 * (want - tone(out)), -110, 110)
    # Pure paper and solid ink stay what they are.
    out = np.clip((image + shift - 128) * HARD + 128, 0, 255)
    return np.where((image > 250) & (scan > 245), 255, np.where((image < 5) & (scan < 10), 0, out)).astype("uint8")


def _enable_blocking_cuda_sync(torch):
    """Tell CUDA to sleep instead of spin-waiting on CPU during GPU synchronization."""
    tlib = os.path.dirname(torch.__file__) + "/lib"
    for p in glob.glob(tlib + "/*cuda*.so*"):
        try:
            fn = getattr(ctypes.CDLL(p), "cudaSetDeviceFlags", None)
            if fn:
                fn(4)  # cudaDeviceScheduleBlockingSync
                return
        except OSError:
            continue


def main(paths):
    CACHE.mkdir(parents=True, exist_ok=True)
    # Acquire the lock before importing torch so waiting workers never spawn duplicate processes.
    with open(CACHE / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready_fd = os.environ.get("MT_ENLARGE_READY_FD")
        if ready_fd is not None:
            try:
                os.write(int(ready_fd), b"1")
                os.close(int(ready_fd))
            except OSError:
                pass
        import torch
        _enable_blocking_cuda_sync(torch)
        import transplant

        if not torch.cuda.is_available():
            sys.exit("no graphics card")
        model = None
        for path in paths:
            page = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            target = place(page)
            if target.is_file():
                continue
            model = model or transplant.SuperRes(str(weights()))
            big = model.upscale_gray(page)
            part = target.with_name(f"{target.stem}.{os.getpid()}.png")
            cv2.imwrite(str(part), big, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            part.replace(target)
        clear_old()


if __name__ == "__main__":
    main(sys.argv[1:])
