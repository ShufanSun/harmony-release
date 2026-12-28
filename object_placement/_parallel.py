"""Run the independent items of a sequential loop on a few threads.

Used where a stage asks the VLM / image-edit API about many items one after
another and no item's request depends on another item's answer: each inpaint
segment, and the questions of one decoration nudge pass.  Those calls take
10-30 s each and were sent one at a time.  The loop's behaviour is kept:

* results come back in input order;
* each item's printed lines are held back and written in input order, so the
  log reads as if the items ran one by one;
* an exception from an item is raised after the lines of the items before it
  (later items may already have run).

SCENEWEAVE_VLM_PARALLEL sets the number of workers (default 4); 1 runs the
plain loop.
"""
from __future__ import annotations

import io
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_WORKERS = 4

_tl = threading.local()
_stdout_lock = threading.Lock()
_stdout_users = [0]
_stdout_real: list = [None]


class _HeldStdout(io.TextIOBase):
    """sys.stdout stand-in: a worker's writes go to its item's buffer."""

    def __init__(self, real):
        self._real = real

    def write(self, s):
        buf = getattr(_tl, "buf", None)
        if buf is None:
            return self._real.write(s)
        buf.append(s)
        return len(s)

    def flush(self):
        if getattr(_tl, "buf", None) is None:
            self._real.flush()

    def __getattr__(self, name):
        return getattr(self._real, name)


def workers() -> int:
    try:
        return max(1, int(os.environ.get("SCENEWEAVE_VLM_PARALLEL", str(DEFAULT_WORKERS))))
    except ValueError:
        return DEFAULT_WORKERS


def ordered_map(fn: Callable[[T], R], items: Iterable[T],
                n_workers: "int | None" = None) -> list[R]:
    """[fn(x) for x in items], with up to n_workers items running at once."""
    items = list(items)
    n = workers() if n_workers is None else max(1, int(n_workers))
    if n == 1 or len(items) < 2 or getattr(_tl, "buf", None) is not None:
        return [fn(x) for x in items]              # plain loop (also inside a worker)

    def _run(x):
        _tl.buf = buf = []
        try:
            return fn(x), buf, None
        except Exception as e:                      # raised in order by the caller
            return None, buf, e
        finally:
            _tl.buf = None

    with _stdout_lock:
        if _stdout_users[0] == 0:
            _stdout_real[0] = sys.stdout
            sys.stdout = _HeldStdout(sys.stdout)
        _stdout_users[0] += 1
    out: list = []
    try:
        with ThreadPoolExecutor(min(n, len(items))) as ex:
            futures = [ex.submit(_run, x) for x in items]
            for f in futures:
                r, buf, err = f.result()
                if buf:
                    sys.stdout.write("".join(buf))
                    sys.stdout.flush()
                if err is not None:
                    for g in futures:
                        g.cancel()
                    raise err
                out.append(r)
    finally:
        with _stdout_lock:
            _stdout_users[0] -= 1
            if _stdout_users[0] == 0:
                sys.stdout = _stdout_real[0]
    return out
