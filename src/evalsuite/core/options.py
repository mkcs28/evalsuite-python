"""Checks for scalar options (counts, sizes, probabilities, seeds), shared by every public function so that a
wrong value gets a clear :class:`InputValidationError` naming the option, never a raw ``TypeError`` from deep
inside NumPy, an ``OverflowError`` or a hang."""

from __future__ import annotations

import math
import numbers
from typing import Any, Optional

import numpy as np

from .exceptions import InputValidationError

__all__ = ["as_float", "as_int", "as_list", "make_rng"]

#: Upper bound for resample / permutation / sample counts: far above any useful value, low enough that a typo
#: (an extra zero or three) fails at once instead of running for hours or exhausting memory.
MAX_DRAWS = 10_000_000


def as_int(value: Any, name: str, *, minimum: Optional[int] = None, maximum: Optional[int] = None) -> int:
    """``value`` as a Python int: an integer (or an integral float such as ``1e3``) within the bounds."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InputValidationError(f"{name} must be an integer; got {value!r}.")
    if isinstance(value, numbers.Integral):
        out = int(value)
    else:
        f = float(value)
        if not math.isfinite(f) or f != math.floor(f):
            raise InputValidationError(f"{name} must be a whole number; got {value!r}.")
        out = int(f)
    if minimum is not None and out < minimum:
        raise InputValidationError(f"{name} must be at least {minimum}; got {out}.")
    if maximum is not None and out > maximum:
        raise InputValidationError(f"{name} must be at most {maximum:,}; got {out:,}.")
    return out


def as_float(
    value: Any,
    name: str,
    *,
    low: Optional[float] = None,
    high: Optional[float] = None,
    low_open: bool = False,
    high_open: bool = False,
    finite: bool = True,
) -> float:
    """``value`` as a float within [low, high] (open ends when asked); NaN is always rejected."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InputValidationError(f"{name} must be a single number; got {value!r}.")
    f = float(value)
    if math.isnan(f) or (finite and math.isinf(f)):
        raise InputValidationError(f"{name} must be a finite number; got {value!r}.")
    if low is not None and (f < low or (low_open and f == low)):
        raise InputValidationError(f"{name} must be {'>' if low_open else '≥'} {low:g}; got {f:g}.")
    if high is not None and (f > high or (high_open and f == high)):
        raise InputValidationError(f"{name} must be {'<' if high_open else '≤'} {high:g}; got {f:g}.")
    return f


def make_rng(random_state: Any, name: str = "random_state") -> np.random.Generator:
    """``np.random.default_rng(random_state)`` for ``None``, a non-negative integer, a ``SeedSequence`` or a
    ``Generator``; anything else is rejected with a clear message. Valid seeds give exactly NumPy's stream."""
    if random_state is None or isinstance(random_state, (np.random.Generator, np.random.SeedSequence)):
        return np.random.default_rng(random_state)
    if isinstance(random_state, np.random.BitGenerator):
        return np.random.default_rng(random_state)
    if isinstance(random_state, bool) or not isinstance(random_state, numbers.Integral):
        raise InputValidationError(f"{name} must be None or a non-negative integer; got {random_state!r}.")
    if random_state < 0:
        raise InputValidationError(f"{name} must be None or a non-negative integer; got {random_state}.")
    return np.random.default_rng(int(random_state))


def as_list(value: Any, name: str) -> list[Any]:
    """``value`` as a list (one entry per example): None, a single number or another non-iterable is rejected
    with a clear message instead of ``TypeError: ... is not iterable``."""
    if value is None:
        raise InputValidationError(f"{name} is required but was None.")
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            raise InputValidationError(f"{name} must be a list (one entry per example), not a single value.")
        return list(value.tolist())
    try:
        return list(value)
    except TypeError:
        raise InputValidationError(
            f"{name} must be a list (one entry per example), not {type(value).__name__}."
        ) from None
