"""Several pages of one chapter at once, in processes which share what was loaded before the split."""
import contextlib
import ctypes
import gc
import fcntl
import multiprocessing
from multiprocessing import connection
import os
from pathlib import Path
import tempfile
import threading
import time

import cv2


_desk = None  # In a page worker, its line to the process which owns the graphics card.


def ask(service, *args):
    """Have the first process do something which needs the graphics card."""
    _desk.send((service, args))
    fine, answer = _desk.recv()
    if not fine:
        raise RuntimeError(f"{service}: {answer}")
    return answer


def asking():
    """Whether this process has to ask for everything which needs the graphics card."""
    return _desk is not None


def share_pages(work, workers, out, services=None, ahead=None, claims=None):
    """Run work(claims) in several processes, which take the next page nobody has begun.

    They are split off after everything is loaded, so that they share it. A graphics card session
    takes much memory in every process. With services, a table of functions, only this process
    has one, and answers what the others ask. ahead is run beside them. claims is a folder in which
    several runs agree on who takes which page.
    """
    cv2.setNumThreads(1)  # Threads would not outlive the split, and cost more than they give on lines of text.
    context = multiprocessing.get_context("fork")
    gc.freeze()  # The collector need not look through what stays loaded, which would also copy it into every process.
    lines = [context.Pipe() for _ in range(workers)] if services else []

    def begin(claims, own):
        global _desk
        for i, (here, there) in enumerate(lines):
            here.close()
            if i != own:
                there.close()
        if lines:
            _desk = lines[own][1]
        work(claims)

    with (contextlib.nullcontext(claims) if claims else tempfile.TemporaryDirectory(prefix="claims-", dir=out)) as claims:
        running = [context.Process(target=begin, args=(claims, i)) for i in range(workers)]
        try:
            for p in running:
                p.start()
            for _, there in lines:
                there.close()
            if ahead:
                ahead.thread.start()  # Never before the split, which copies no threads.
            serve([here for here, _ in lines], services)
            for p in running:
                p.join()
        finally:
            for p in running:
                if p.is_alive():
                    p.kill()


def serve(lines, services):
    """Answer the page workers until all of them have hung up."""
    while lines:
        for line in connection.wait(lines):
            try:
                service, args = line.recv()
            except (EOFError, OSError):
                lines.remove(line)
                continue
            try:
                answer = True, services[service](*args)
            except Exception as e:
                answer = False, repr(e)
            try:
                line.send(answer)
            except OSError:
                pass  # That worker has died. The next look at its line says so as well.


def tidy():
    """Give memory of the finished page back, which the allocator would keep for the next one."""
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except AttributeError:
        pass  # Only the GNU library has it.


def claimed(claims, number):
    """Whether this process may do the page: the first one to ask gets it."""
    try:
        os.close(os.open(Path(claims) / str(number), os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def turns(claims, numbers, wide=()):
    """The pages this process gets, in the given order. Only two of the wide ones are made at a time.

    Those take twice the memory, and would otherwise all stand at the beginning.
    """
    left = list(numbers)
    slots = [open(Path(claims) / f"wide{i}", "w") for i in range(2)]
    try:
        while left:
            left = [n for n in left if not (Path(claims) / str(n)).exists()]
            for n in left:
                slot = None
                if n in wide and (slot := next(filter(held, slots), None)) is None:
                    continue
                if claimed(claims, n):
                    yield n
                if slot:
                    fcntl.flock(slot, fcntl.LOCK_UN)
                break
            else:
                if left:  # Only wide ones, and others are at two of them.
                    time.sleep(0.2)
    finally:
        for slot in slots:
            slot.close()


def held(slot):
    """Whether this process got the lock."""
    try:
        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def wide_pages(sizes):
    """Those of the numbered pages which are much larger than most."""
    usual = sorted(sizes.values())[len(sizes) // 2]
    return {n for n, size in sizes.items() if size > 1.5 * usual}


class Ahead:
    """Do something with every page as soon as it is finished, while others are still being made."""

    def __init__(self, work, pages, finished):
        self.work, self.left, self.finished = work, list(pages), finished
        self.over = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while self.left:
            last = self.over.is_set()
            ready = [p for p in self.left if self.finished(p)]
            if ready:
                self.left = [p for p in self.left if p not in ready]
                try:
                    self.work(ready)
                except Exception as e:  # It is done again in its own time.
                    print(f"not done ahead: {e!r}", flush=True)
            elif last:
                return
            else:
                self.over.wait(0.3)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.over.set()
        if self.thread.is_alive():
            self.thread.join()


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
