"""NumPy on demand, for the modules that the list fast path touches (results, dispatch): ``import evalsuite`` and
a metric on plain lists never load NumPy; anything that needs it imports it on first use."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["np", "is_ndarray"]


class _LazyNumpy:
    def __getattr__(self, name: str) -> Any:
        import numpy

        return getattr(numpy, name)


np: Any = _LazyNumpy()


def is_ndarray(value: Any) -> TypeGuard[npt.NDArray[Any]]:
    """Whether ``value`` is a NumPy array, without importing NumPy (if it is not loaded, nothing is an array)."""
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(value, numpy.ndarray)
