"""Centralised input validation.

Inputs are converted to NumPy once, checked once, and never modified in place.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal, Optional

import numpy as np
from numpy.typing import NDArray

from .exceptions import InputValidationError, UndefinedMetricWarning
from .types import ArrayLike, FloatArray, ZeroDivision

__all__ = [
    "TargetType",
    "check_consistent_length",
    "resolve_labels",
    "safe_divide",
    "target_type",
    "to_numpy",
    "validate_probabilities",
    "validate_sample_weight",
    "validate_zero_division",
]

TargetType = Literal["binary", "multiclass", "multilabel", "continuous"]


def numeric(x: Any, name: str) -> NDArray[Any]:
    """``np.asarray(x, dtype=float64)`` with an :class:`InputValidationError` naming ``name`` when ``x`` holds
    values that are not numbers (strings, None, objects)."""
    try:
        return np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        try:
            sample = next((v for v in np.asarray(x, dtype=object).ravel() if not _is_number(v)), None)
        except (TypeError, ValueError):  # pragma: no cover - object arrays hold anything
            sample = None
        if sample is None:
            raise InputValidationError(
                f"{name} must be numbers or a rectangular array of numbers (rows of equal length)."
            ) from None
        raise InputValidationError(f"{name} must contain numbers; found {sample!r}.") from None


def items_of(x: Any, name: str) -> list[Any]:
    """``list(x)`` for a sequence argument, with an :class:`InputValidationError` naming ``name`` for None,
    a bare number or another non-iterable (a single string is not split into characters by callers)."""
    if x is None:
        raise InputValidationError(f"{name} is required but was None.")
    try:
        return list(x)
    except TypeError:
        raise InputValidationError(f"{name} must be a list (or array); got {type(x).__name__}.") from None


def labels_of(x: Any, name: str) -> list[Any]:
    """:func:`items_of` whose items must be hashable labels or strings (not nested lists or dicts)."""
    out = items_of(x, name)
    for v in out:
        try:
            hash(v)
        except TypeError:
            raise InputValidationError(
                f"{name} must hold single labels or strings; found a {type(v).__name__}: {v!r}."
            ) from None
    return out


def _is_number(v: Any) -> bool:
    try:
        float(v)
    except (TypeError, ValueError):
        return False
    return True


def from_tensor(x: Any, name: str) -> Any:
    """A deep-learning tensor (PyTorch, JAX, CuPy, TensorFlow), on the CPU or a GPU, as a NumPy array; anything
    else unchanged. Recognised by its type's module, without importing any of those libraries, so plain NumPy and
    list input never pays for it. GPU data is copied to the host once; the values are unchanged."""
    module = type(x).__module__.split(".", 1)[0]
    try:
        if module == "torch":
            t = x.detach()
            if str(t.dtype) == "torch.bfloat16":
                t = t.float()  # NumPy has no bfloat16
            return t.cpu().numpy()
        if module == "cupy":
            return x.get()
        if module in ("jax", "jaxlib", "tensorflow"):
            return np.asarray(x)
    except Exception as exc:
        raise InputValidationError(f"{name}: could not read the {module} tensor ({exc}).") from exc
    return x


def to_numpy(x: ArrayLike, name: str, *, allow_2d: bool = False) -> NDArray[Any]:
    """Convert array-likes (lists, NumPy arrays, pandas objects) to a NumPy array without copying
    when possible. Raises :class:`InputValidationError` for None, scalars, empty input or bad shapes."""
    if x is None:
        raise InputValidationError(f"{name} is required but was None.")
    if not isinstance(x, np.ndarray):
        x = from_tensor(x, name)
    values = getattr(x, "to_numpy", None)
    try:
        arr = np.asarray(values() if callable(values) else x)
    except ValueError:
        raise InputValidationError(f"{name} must be a rectangular array (rows of equal length).") from None
    if arr.ndim == 0:
        raise InputValidationError(f"{name} must be one-dimensional array-like; received a scalar.")
    if arr.ndim == 2 and arr.shape[1] == 1 and not allow_2d:
        arr = arr.ravel()
    if arr.ndim > (2 if allow_2d else 1):
        expected = "1-D or 2-D" if allow_2d else "1-D"
        raise InputValidationError(f"{name} must be {expected}; received an array with shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise InputValidationError(f"{name} is empty. Provide at least one observation.")
    if (
        arr.ndim == 1
        and arr.dtype.kind in "US"
        and isinstance(x, (list, tuple))
        and not all(isinstance(v, (str, bytes)) for v in x)
    ):
        # NumPy silently turns [0, "a"] into ["0", "a"]; a mix of numbers and strings is almost always a bug.
        raise InputValidationError(f"{name} mixes numbers and strings; use one label type throughout.")
    return arr


def _label_kind(arr: NDArray[Any]) -> str:
    if arr.dtype.kind in "US":
        return "string"
    if arr.dtype.kind in "biuf":
        return "number"
    return "other"


def check_finite(arr: NDArray[Any], name: str) -> None:
    if arr.dtype.kind in "fc" and not np.all(np.isfinite(arr)):  # integers and booleans are always finite
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise InputValidationError(
            f"{name} contains {n_nan} NaN and {n_inf} infinite value(s). Remove or impute them before evaluating."
        )


def check_consistent_length(**arrays: Optional[NDArray[Any]]) -> int:
    """All given arrays must have the same number of observations; returns that number."""
    lengths = {name: a.shape[0] for name, a in arrays.items() if a is not None}
    if len(set(lengths.values())) > 1:
        detail = " and ".join(f"{k}={v}" for k, v in lengths.items())
        names = " and ".join(lengths)
        raise InputValidationError(f"{names} must contain the same number of observations. Received {detail}.")
    return int(next(iter(lengths.values())))


def validate_sample_weight(sample_weight: Optional[ArrayLike], n: int) -> Optional[FloatArray]:
    if sample_weight is None:
        return None
    w = to_numpy(sample_weight, "sample_weight").astype(np.float64, copy=False)
    check_finite(w, "sample_weight")
    if w.shape[0] != n:
        raise InputValidationError(
            f"sample_weight must contain one weight per observation. Received {w.shape[0]} for {n} observations."
        )
    if np.any(w < 0):
        raise InputValidationError("sample_weight must be non-negative.")
    if w.sum() == 0:
        raise InputValidationError("sample_weight must not sum to zero.")
    return w


def unique_labels(y: NDArray[Any]) -> NDArray[Any]:
    """Sorted unique values, like ``np.unique``. Small-range integer labels (the usual case for class labels)
    are found with one marking pass instead of a sort, which is several times faster on large arrays."""
    if y.size and y.dtype.kind in "iu":
        lo, hi = int(y.min()), int(y.max())
        if hi - lo <= 1:  # min and max are themselves the labels (the binary case): no counting pass
            return np.array([lo] if hi == lo else [lo, hi], dtype=y.dtype)
        if lo > -(2**62) and hi < 2**62 and hi - lo <= max(1024, y.size):
            flat = y.ravel()
            # bincount counts in one pass; offsets in int64 so small dtypes cannot overflow.
            counts = np.bincount(flat if lo == 0 and flat.dtype.itemsize <= 8 else flat.astype(np.int64) - lo)
            return (np.flatnonzero(counts).astype(np.int64) + lo).astype(y.dtype)
    return np.unique(y)


def _has_fraction(y: NDArray[Any]) -> bool:
    """Whether any value is non-integral. Real-valued targets almost always show it in the first few values,
    so a short leading chunk is checked before the whole array."""
    flat = y.ravel()
    if flat.dtype.kind == "f" and not np.all(np.isfinite(flat)):
        return True  # NaN / infinity: not integer labels (finiteness is checked and reported elsewhere)
    head = flat[:1024]
    if not np.all(np.mod(head, 1) == 0):
        return True
    return flat.size > head.size and not np.all(np.mod(flat[head.size :], 1) == 0)


def target_type(y: NDArray[Any]) -> TargetType:
    """Infer the type of a label array."""
    if y.ndim == 2:
        if y.shape[1] > 1 and np.isin(y, (0, 1)).all():
            return "multilabel"
        if y.dtype.kind in "f" and _has_fraction(y):
            return "continuous"  # multi-output regression
        raise InputValidationError(
            "2-D targets must be a binary indicator matrix (0/1, one column per label) for multilabel tasks; "
            f"received shape {y.shape} with values other than 0 and 1."
        )
    if y.dtype.kind in "f" and _has_fraction(y):
        return "continuous"
    try:
        n_unique = unique_labels(y).shape[0]
    except TypeError as exc:
        raise InputValidationError(
            "Labels must be mutually comparable (for example all integers or all strings); found a mix of types."
        ) from exc
    return "binary" if n_unique <= 2 else "multiclass"


def resolve_labels(
    y_true: NDArray[Any], y_pred: Optional[NDArray[Any]], labels: Optional[ArrayLike]
) -> NDArray[Any]:
    """Sorted labels present in y_true or y_pred, or the user's explicit list (order kept)."""
    if labels is not None:
        lab = to_numpy(labels, "labels")
        if np.unique(lab).shape[0] != lab.shape[0]:
            raise InputValidationError("labels contains duplicates.")
        return lab
    if y_pred is not None and {_label_kind(y_true), _label_kind(y_pred)} == {"string", "number"}:
        raise InputValidationError(
            f"y_true has {_label_kind(y_true)} labels but y_pred has {_label_kind(y_pred)} labels; "
            "use the same label type in both (for example map class names to integers first)."
        )
    if (
        y_pred is not None
        and y_true.dtype.kind in "iu"
        and y_pred.dtype.kind in "iu"
        and y_true.dtype == y_pred.dtype
    ):
        # Union of each array's labels: no concatenated copy of the data.
        return np.union1d(unique_labels(y_true), unique_labels(y_pred)).astype(y_true.dtype)
    present = y_true if y_pred is None else np.concatenate([y_true, y_pred])
    try:
        return unique_labels(present)
    except TypeError as exc:
        raise InputValidationError(
            "Labels in y_true and y_pred must be mutually comparable (for example all integers or all strings)."
        ) from exc


def validate_probabilities(
    y_prob: ArrayLike,
    n: int,
    *,
    n_classes: Optional[int] = None,
    name: str = "y_prob",
    rows_sum_to_one: bool = True,
    unit: str = "class",
) -> FloatArray:
    """Probabilities in [0, 1]. For multiclass (2-D), one column per class and rows summing to 1.
    Multilabel probabilities are independent per label (``rows_sum_to_one=False``)."""
    p = numeric(to_numpy(y_prob, name, allow_2d=True), name)
    check_finite(p, name)
    if p.shape[0] != n:
        raise InputValidationError(
            f"{name} must contain one row per observation. Received {p.shape[0]} for {n} observations."
        )
    if np.any(p < 0) or np.any(p > 1):
        raise InputValidationError(
            f"{name} must contain probabilities in [0, 1]; found values from {float(np.min(p)):.4g} to "
            f"{float(np.max(p)):.4g}. "
            "If these are scores or logits, convert them to probabilities first."
        )
    if p.ndim == 2:
        if n_classes is not None and p.shape[1] != n_classes:
            raise InputValidationError(
                f"{name} has {p.shape[1]} columns but there are {n_classes} {unit}es. "
                f"Provide one probability column per {unit}, in label order."
                if unit == "class"
                else f"{name} has {p.shape[1]} columns but there are {n_classes} {unit}s. "
                f"Provide one probability column per {unit}."
            )
        sums = p.sum(axis=1)
        if rows_sum_to_one and not np.allclose(sums, 1.0, atol=1e-6):
            worst = float(np.abs(sums - 1).max())
            raise InputValidationError(
                f"Each row of {name} must sum to 1 for multiclass probabilities (largest deviation {worst:.3g})."
            )
    return p


def validate_zero_division(zero_division: ZeroDivision) -> ZeroDivision:
    if zero_division == "warn":
        return zero_division
    if isinstance(zero_division, bool) or not isinstance(zero_division, (int, float)):
        raise InputValidationError('zero_division must be "warn", 0, 1 or np.nan.')
    z = float(zero_division)
    if math.isnan(z) or 0 <= z <= 1:
        return z
    raise InputValidationError('zero_division must be "warn", 0, 1 or np.nan.')


def safe_divide(
    num: NDArray[np.float64] | float,
    den: NDArray[np.float64] | float,
    *,
    zero_division: ZeroDivision = "warn",
    metric: str = "metric",
) -> NDArray[np.float64]:
    """Element-wise num/den. Where den == 0 the result is ``zero_division``.

    ``"warn"`` (default) returns 0 and emits :class:`UndefinedMetricWarning`, matching scikit-learn's
    convention; pass ``zero_division=np.nan`` to propagate undefined values instead. Never silent.
    """
    num_a = np.asarray(num, dtype=np.float64)
    den_a = np.asarray(den, dtype=np.float64)
    zero = den_a == 0
    out = np.divide(num_a, den_a, out=np.zeros(np.broadcast(num_a, den_a).shape), where=~zero)
    if np.any(zero):
        if zero_division == "warn":
            warnings.warn(
                f"{metric} is undefined for {int(np.sum(zero))} case(s) because the denominator is zero; "
                "using 0. Set zero_division=0, 1 or np.nan to choose the value explicitly.",
                UndefinedMetricWarning,
                stacklevel=4,
            )
            out[zero] = 0.0
        else:
            out[zero] = float(zero_division)
    return out


def from_data(data: Any, value: Any, name: str) -> Any:
    """``value`` itself, or, when ``data`` (a pandas or Polars DataFrame, or any mapping of columns) is given and
    ``value`` is a string, that column of ``data`` as a NumPy array."""
    if data is None or not isinstance(value, str):
        return value
    try:
        col = data[value]
    except Exception as exc:
        found = getattr(data, "columns", None)
        if found is None and hasattr(data, "keys"):
            found = data.keys()
        cols = [] if found is None else list(found)
        shown = ", ".join(map(str, cols[:20])) + (" ..." if len(cols) > 20 else "")
        raise InputValidationError(f"{name}: no column {value!r} in data. Columns: {shown}.") from exc
    to = getattr(col, "to_numpy", None)
    return to() if callable(to) else np.asarray(col)
