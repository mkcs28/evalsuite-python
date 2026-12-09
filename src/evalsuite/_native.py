"""Access to the compiled core (``evalsuite._core``, built from rust/).

Module notes and examples: docs/modules.md#evalsuite_native.
"""

from __future__ import annotations

import os
from typing import Any, Optional

core: Optional[Any]
if os.environ.get("EVALSUITE_PURE_PYTHON", "").strip().lower() in ("1", "true", "yes", "on"):
    core = None
else:
    try:
        from . import _core as core  # type: ignore[no-redef]
    except ImportError:  # pure-Python wheel or source checkout without a build
        core = None

HAVE_NATIVE = core is not None


def python_threads() -> int:
    """Threads for pure-Python loops: more than one only on a free-threaded Python (no GIL), where threads run
    in parallel; ``EVALSUITE_NUM_THREADS`` caps it, as it caps the compiled core."""
    import os
    import sys

    gil = getattr(sys, "_is_gil_enabled", None)
    if gil is None or gil():
        return 1
    n = os.cpu_count() or 1
    cap = os.environ.get("EVALSUITE_NUM_THREADS", "").strip()
    if cap.isdigit() and int(cap) > 0:
        n = min(n, int(cap))
    return max(1, n)


def backend() -> str:
    """``"rust"`` when the compiled core is in use, ``"python"`` otherwise."""
    return "rust" if HAVE_NATIVE else "python"


def array_view(arr: Any, dtype: Any) -> tuple[Any, tuple[int, int]]:
    """A C-contiguous array of exactly ``dtype`` and its ``(data address, element count)`` view for the core.

    The returned array must stay referenced (keep it in a local variable) until the core call returns; the
    core only reads from it. (``ascontiguousarray`` with a dtype always returns a C-contiguous array of that
    dtype, so no further check is needed; this runs on every core call, so it is kept minimal.)"""
    a = _ascontiguous(arr, dtype=dtype)
    return a, (a.__array_interface__["data"][0], a.size)


def _ascontiguous(arr: Any, dtype: Any) -> Any:
    import numpy as np

    global _ascontiguous
    _ascontiguous = np.ascontiguousarray  # type: ignore[assignment]  # bind NumPy once (importing evalsuite itself stays NumPy-free)
    return _ascontiguous(arr, dtype=dtype)


class Vocab:
    """Maps tokens to consecutive integer ids (0, 1, 2, …) so token sequences can cross into the compiled core."""

    __slots__ = ("ids",)

    def __init__(self) -> None:
        self.ids: dict[Any, int] = {}

    def encode(self, tokens: Any) -> list[int]:
        ids = self.ids
        get = ids.get
        out = []
        for t in tokens:
            i = get(t)
            if i is None:
                i = ids[t] = len(ids)
            out.append(i)
        return out
