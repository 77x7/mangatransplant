"""Several pages of one chapter at once, in processes which share what was loaded before the split."""
import multiprocessing
import os
from pathlib import Path
import tempfile

import cv2


def share_pages(work, workers, out):
    """Run work(claims) in several processes, which take the next page nobody has begun.

    They are split off after everything is loaded, so that they share it.
    """
    cv2.setNumThreads(1)  # Threads would not outlive the split, and cost more than they give on lines of text.
    context = multiprocessing.get_context("fork")
    with tempfile.TemporaryDirectory(prefix="claims-", dir=out) as claims:
        running = [context.Process(target=work, args=(claims,)) for _ in range(workers)]
        try:
            for p in running:
                p.start()
            for p in running:
                p.join()
        finally:
            for p in running:
                if p.is_alive():
                    p.kill()


def claimed(claims, number):
    """Whether this process may do the page: the first one to ask gets it."""
    try:
        os.close(os.open(Path(claims) / str(number), os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


class Later:
    """A model which is loaded on first use, because a graphics card session cannot be split."""

    def __init__(self, make, **known):
        self.__dict__.update(known, _make=make, _made=None)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if self._made is None:
            self.__dict__["_made"] = self._make()
        return getattr(self._made, name)
