"""Exception hierarchy.

Every message says what failed, why, and how to fix it.
"""

from __future__ import annotations

import contextlib
import sys
from typing import Any

__all__ = [
    "EvalSuiteDeprecationWarning",
    "EvalSuiteError",
    "InputValidationError",
    "MetricInputError",
    "OptionalDependencyError",
    "StatisticalTestError",
    "UndefinedMetricWarning",
    "UnsupportedTaskError",
]


class EvalSuiteError(Exception):
    """Base class for all EvalSuite errors."""


def _did_you_mean(message: str, caller: Any) -> str:
    """``message`` plus "Did you mean 'macro'?" when it lists the allowed values of an option (``average must be
    'a', 'b' or 'c'`` / ``average='marco' is not supported. Use one of: ...``) and the value given is a near miss.
    The value comes from the message itself or from the raising function's argument of that name."""
    import difflib
    import re

    value: Any = None
    m = re.match(r"(\w+) must be ((?:(?:None|'[^']+')(?:, | or ))+'[^']+')", message)
    if m:
        options = re.findall(r"'([^']+)'", m.group(2))
        value = caller.f_locals.get(m.group(1)) if caller is not None else None
    else:
        m = re.match(r"(\w+)='([^']*)' is not supported.*?(?:Use one of|one of)[: ]+(.*)", message, flags=re.S)
        if not m:
            return message
        value, options = m.group(2), re.findall(r"'([^']+)'", m.group(3))
    if not isinstance(value, str) or not value or value in options:
        return message
    close = difflib.get_close_matches(value.lower(), options, n=1, cutoff=0.6)
    return f"{message} Did you mean {close[0]!r}?" if close else message


class _SuggestingError(EvalSuiteError):
    def __init__(self, *args: Any) -> None:
        if len(args) == 1 and isinstance(args[0], str) and "'" in args[0]:
            with contextlib.suppress(Exception):  # never let a hint break the error itself
                args = (_did_you_mean(args[0], sys._getframe(1)),)
        super().__init__(*args)


class InputValidationError(_SuggestingError, ValueError):
    """Inputs have the wrong shape, length, type or values."""


class MetricInputError(EvalSuiteError, ValueError):
    """Inputs are valid arrays but outside the domain a metric is defined on."""


class UnsupportedTaskError(_SuggestingError, ValueError):
    """The requested task or averaging mode is not supported for this metric."""


class OptionalDependencyError(EvalSuiteError, ImportError):
    """A feature needs an optional dependency that is not installed."""

    def __init__(self, package: str, extra: str, feature: str) -> None:
        super().__init__(
            f"{feature} requires the optional dependency '{package}'. "
            f'Install it with: pip install "evalsuite-python[{extra}]"'
        )
        self.package = package
        self.extra = extra


class StatisticalTestError(EvalSuiteError, ValueError):
    """A statistical procedure cannot be applied to the given data."""


class UndefinedMetricWarning(UserWarning):
    """A metric is undefined for the input (for example a zero denominator)."""


class EvalSuiteDeprecationWarning(DeprecationWarning):
    """A public name or argument that will be removed in the next major version (see the deprecation policy)."""


def deprecated(old: str, new: str, *, since: str, stacklevel: int = 3) -> None:
    """Warn that ``old`` is deprecated in favour of ``new`` (used by EvalSuite itself; part of the policy in
    ``docs/deprecation.md``)."""
    import warnings

    warnings.warn(
        f"{old} is deprecated since EvalSuite {since} and will be removed in the next major version; use {new}.",
        EvalSuiteDeprecationWarning,
        stacklevel=stacklevel,
    )
