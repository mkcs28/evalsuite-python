"""Opt-in progress display for long resampling jobs (``progress=True``): tqdm when it is installed, otherwise a
single updating line on stderr. It never changes a result."""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any, Optional

__all__ = ["Progress", "progress_scope", "current"]


class Progress:
    """Counts finished units of work (metric × batch of resamples) and shows the share done."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.total = 0
        self.done = 0
        self._bar: Any = None
        self._last = 0.0
        try:
            from tqdm.auto import tqdm  # type: ignore[import-untyped,unused-ignore]

            self._bar = tqdm(total=0, desc=label, unit="step", leave=False)
        except Exception:
            self._bar = None

    def add_total(self, units: int) -> None:
        self.total += units
        if self._bar is not None:
            self._bar.total = self.total
            self._bar.refresh()

    def step(self, units: int = 1) -> None:
        self.done += units
        if self._bar is not None:
            self._bar.update(units)
            return
        now = time.monotonic()
        if now - self._last >= 0.1 or self.done >= self.total:
            self._last = now
            pct = 100 * self.done / self.total if self.total else 100.0
            sys.stderr.write(f"\r{self.label}: {pct:5.1f}% ({self.done}/{self.total})")
            sys.stderr.flush()

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
        elif self.total:
            sys.stderr.write("\r" + " " * (len(self.label) + 30) + "\r")
            sys.stderr.flush()


_CURRENT: ContextVar[Optional[Progress]] = ContextVar("evalsuite_progress", default=None)


def current() -> Optional[Progress]:
    """The progress display of the running call, if one asked for it."""
    return _CURRENT.get()


@contextlib.contextmanager
def progress_scope(enabled: Any, label: str) -> Iterator[Optional[Progress]]:
    """Show progress inside this block when ``enabled``; an outer display (evaluate around compare) is reused."""
    if not enabled or _CURRENT.get() is not None:
        yield _CURRENT.get()
        return
    bar = Progress(label)
    token = _CURRENT.set(bar)
    try:
        yield bar
    finally:
        _CURRENT.reset(token)
        bar.close()
