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


def _cgroup_cpus() -> Optional[float]:
    """CPU quota of the container (Linux cgroups v2, then v1), in CPUs; ``None`` without a quota."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as fh:
            quota, period = fh.read().split()[:2]
        if quota != "max" and float(period) > 0:
            return float(quota) / float(period)
        return None
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="ascii") as fh:
            q = float(fh.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="ascii") as fh:
            per = float(fh.read())
        return q / per if q > 0 and per > 0 else None
    except (OSError, ValueError):
        return None


def _physical_cores() -> Optional[int]:
    """Physical cores (Linux sysfs topology); ``None`` where the system does not say."""
    try:
        base = "/sys/devices/system/cpu"
        seen = set()
        for name in os.listdir(base):
            if name.startswith("cpu") and name[3:].isdigit():
                try:
                    with open(f"{base}/{name}/topology/core_cpus_list", encoding="ascii") as fh:
                        seen.add(fh.read().strip())
                except OSError:
                    with open(f"{base}/{name}/topology/thread_siblings_list", encoding="ascii") as fh:
                        seen.add(fh.read().strip())
        return len(seen) or None
    except OSError:
        return None


def _usable_cpus() -> int:
    """CPUs this process may run on: the affinity mask (``os.process_cpu_count``), capped by a container quota."""
    n = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    quota = _cgroup_cpus()
    if quota is not None:
        n = min(n, max(1, int(quota + 0.999)))
    return max(1, n)


_THREADS: Optional[int] = None  # set by set_num_threads(); None = automatic
_MAX_THREADS = 4096


def _env_threads() -> Optional[int]:
    cap = os.environ.get("EVALSUITE_NUM_THREADS", "").strip()
    return int(cap) if cap.isdigit() and int(cap) > 0 else None


def get_num_threads() -> int:
    """Worker threads EvalSuite uses for parallel work, in the compiled core and in Python: the number set with
    :func:`set_num_threads`, else ``EVALSUITE_NUM_THREADS``, else one per CPU this process may use (CPU affinity
    and container quotas respected). Results never depend on it."""
    if _THREADS is not None:
        return _THREADS
    return _env_threads() or _usable_cpus()


def set_num_threads(n: Optional[int] = None) -> int:
    """Use ``n`` worker threads from now on (``None`` or 0: automatic, one per usable CPU); returns the number in
    use. Applies to the compiled core and to EvalSuite's Python thread pools. Results never depend on it."""
    global _THREADS
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= _MAX_THREADS):
        from .core.exceptions import InputValidationError

        raise InputValidationError(f"n must be None or an integer from 0 to {_MAX_THREADS}; got {n!r}.")
    _THREADS = n or None
    if core is not None and hasattr(core, "set_num_threads"):
        core.set_num_threads(_THREADS or _env_threads() or 0)
    return get_num_threads()


def cpu_info() -> dict[str, Any]:
    """The CPU configuration EvalSuite sizes its thread pools from: logical CPUs, CPUs this process may use
    (affinity), the container CPU quota, physical cores where known, whether Python runs without the GIL, and the
    threads in use (Python and compiled core)."""
    import sys

    gil = getattr(sys, "_is_gil_enabled", None)
    return {
        "logical_cpus": os.cpu_count(),
        "usable_cpus": _usable_cpus(),
        "container_quota": _cgroup_cpus(),
        "physical_cores": _physical_cores(),
        "free_threaded": gil is not None and not gil(),
        "threads": get_num_threads(),
        "core_threads": core.num_threads() if core is not None and hasattr(core, "num_threads") else None,
        "backend": backend(),
    }


def python_threads() -> int:
    """Threads for pure-Python loops: more than one only on a free-threaded Python (no GIL), where threads run in
    parallel; otherwise the GIL would serialise them."""
    import sys

    gil = getattr(sys, "_is_gil_enabled", None)
    if gil is None or gil():
        return 1
    return get_num_threads()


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
