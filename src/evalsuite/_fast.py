"""The automatic engine choice for the simplest calls.

``es.accuracy``, ``es.precision``, ``es.recall``, ``es.specificity``, ``es.f1``, ``es.balanced_accuracy``,
``es.mcc``, ``es.brier_score``, ``es.mae``, ``es.mse``, ``es.rmse`` and ``es.r2`` look at their inputs first: plain
Python lists (or tuples) of 0/1 ints, or of finite numbers (probabilities in [0, 1] for the Brier score), with
the default options, are computed straight from the lists by the compiled core, without loading
NumPy or building arrays. Everything else (arrays, data frames, tensors, other labels, weights, options, empty
classes) goes to the full implementation, which also decides every warning. Both give the same result object
and the same value, bit for bit (the core sums as NumPy does); ``tests/test_fast_path.py`` checks it.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

from ._native import core

if TYPE_CHECKING:  # the same annotations as the full implementations (strings at run time)
    from .core.result import MetricResult
    from .core.types import ArrayLike, ZeroDivision
    from .regression.metrics import Multioutput

__all__ = ["FAST", "dispatcher"]

_CLASSIFICATION = "evalsuite.classification.metrics"
_REGRESSION = "evalsuite.regression.metrics"
FAST = {
    "accuracy": _CLASSIFICATION,
    "precision": _CLASSIFICATION,
    "recall": _CLASSIFICATION,
    "specificity": _CLASSIFICATION,
    "f1": _CLASSIFICATION,
    "balanced_accuracy": _CLASSIFICATION,
    "mcc": _CLASSIFICATION,
    "brier_score": _CLASSIFICATION,
    "mae": _REGRESSION,
    "mse": _REGRESSION,
    "rmse": _REGRESSION,
    "r2": _REGRESSION,
}
_DISPLAY = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
    "f1": "F1",
    "balanced_accuracy": "Balanced accuracy",
    "mcc": "MCC",
    "brier_score": "Brier score",
    "mae": "MAE",
    "mse": "MSE",
    "rmse": "RMSE",
    "r2": "R²",
}
_BINARY_PARAMS = {"average": "binary", "zero_division": "warn", "pos_label": 1}


def _real(name: str) -> Callable[..., Any]:
    fn: Callable[..., Any] = getattr(importlib.import_module(FAST[name]), name)
    return fn


def _result(name: str, value: float, params: Optional[dict[str, Any]] = None) -> MetricResult:
    from .core.result import MetricResult

    return MetricResult(name, _DISPLAY[name], value, params or {})


def _binary(name: str, y_true: Any, y_pred: Any) -> Optional[float]:
    """The binary value for 0/1 int lists, or None when the full path must decide (other inputs, a class missing,
    or a zero denominator for either class, where it warns)."""
    counts = core.list_binary_counts(y_true, y_pred) if core is not None else None
    if counts is None:
        return None
    tp, fp, fn, tn = (float(c) for c in counts)
    if tp + fn + fp == 0 or tn + fp + fn == 0:  # one class absent: not a binary problem
        return None
    if name == "precision":
        num, den, other = tp, tp + fp, tn + fn
    elif name == "recall":
        num, den, other = tp, tp + fn, tn + fp
    elif name == "specificity":
        num, den, other = tn, tn + fp, tp + fn
    else:  # F1, in NumPy's order of operations: (1 + b²) tp / ((1 + b²) tp + b² fn + fp), b = 1
        num, den, other = 2.0 * tp, 2.0 * tp + 1.0 * fn + fp, 2.0 * tn + 1.0 * fp + fn
    if den == 0 or other == 0:
        return None
    return num / den


def _counts(y_true: Any, y_pred: Any) -> Optional[tuple[float, float, float, float]]:
    """Binary counts of 0/1 int lists with both classes present in y_true, else None."""
    counts = core.list_binary_counts(y_true, y_pred) if core is not None else None
    if counts is None:
        return None
    tp, fp, fn, tn = (float(c) for c in counts)
    if tp + fn == 0 or tn + fp == 0:
        return None
    return tp, fp, fn, tn


def _balanced_accuracy(y_true: Any, y_pred: Any) -> Optional[float]:
    c = _counts(y_true, y_pred)
    if c is None:
        return None
    tp, fp, fn, tn = c
    return (tn / (tn + fp) + tp / (tp + fn)) / 2.0  # np.mean of the two recalls, class 0 first


def _mcc(y_true: Any, y_pred: Any) -> Optional[float]:
    c = _counts(y_true, y_pred)
    if c is None:
        return None
    tp, fp, fn, tn = c
    # The full path's NumPy operations on the confusion matrix [[tn, fp], [fn, tp]], in the same order.
    t0, t1, p0, p1 = tn + fp, fn + tp, tn + fn, fp + tp
    trace, s = tn + tp, ((tn + fp) + fn) + tp
    cov_ytyp = trace * s - (t0 * p0 + t1 * p1)
    cov_ypyp = s * s - (p0 * p0 + p1 * p1)
    cov_ytyt = s * s - (t0 * t0 + t1 * t1)
    den = math.sqrt(cov_ytyt * cov_ypyp)
    if den == 0:  # the full path warns
        return None
    return cov_ytyp / den


def _brier(y_true: Any, y_prob: Any) -> Optional[float]:
    if _counts(y_true, y_true) is None:  # 0/1 ints, both classes
        return None
    sums = core.list_regression_sums(y_true, y_prob) if core is not None else None
    if sums is None or not 0 <= min(y_prob) <= max(y_prob) <= 1:
        return None
    return float(sums[1] / sums[4])


def _regression(name: str, y_true: Any, y_pred: Any) -> Optional[float]:
    sums = core.list_regression_sums(y_true, y_pred) if core is not None else None
    if sums is None:
        return None
    abs_sum, sq_sum, _mean, ss_tot, n = sums
    if not (math.isfinite(abs_sum) and math.isfinite(ss_tot)):  # overflow: the full path warns
        return None
    if name == "mae":
        return float(abs_sum / n)
    mse = sq_sum / n
    if not math.isfinite(mse):  # overflow: the full path rescales
        return None
    if name == "mse":
        return float(mse)
    if name == "rmse":
        return math.sqrt(mse)
    if ss_tot == 0:  # constant y_true: the full path warns
        return None
    return float(1 - sq_sum / ss_tot)


def dispatcher(name: str) -> Callable[..., Any]:
    """``es.<name>``: the list fast path when it applies, else the full implementation (same signature)."""
    if name == "accuracy":

        def accuracy(
            y_true: ArrayLike, y_pred: ArrayLike, *, sample_weight: Optional[ArrayLike] = None
        ) -> MetricResult:
            if sample_weight is None and core is not None:
                counts = core.list_binary_counts(y_true, y_pred)
                if counts is not None:
                    tp, fp, fn, tn = counts
                    return _result("accuracy", (tp + tn) / (tp + fp + fn + tn))
            acc: MetricResult = _real("accuracy")(y_true, y_pred, sample_weight=sample_weight)
            return acc

        fn: Callable[..., Any] = accuracy
    elif name == "balanced_accuracy":

        def balanced_accuracy(
            y_true: ArrayLike,
            y_pred: ArrayLike,
            *,
            adjusted: bool = False,
            sample_weight: Optional[ArrayLike] = None,
        ) -> MetricResult:
            value = _balanced_accuracy(y_true, y_pred) if adjusted is False and sample_weight is None else None
            if value is not None:
                return _result(name, value, {"adjusted": False})
            ba: MetricResult = _real(name)(y_true, y_pred, adjusted=adjusted, sample_weight=sample_weight)
            return ba

        fn = balanced_accuracy
    elif name == "mcc":

        def mcc(
            y_true: ArrayLike,
            y_pred: ArrayLike,
            *,
            sample_weight: Optional[ArrayLike] = None,
            zero_division: ZeroDivision = "warn",
        ) -> MetricResult:
            plain = sample_weight is None and isinstance(zero_division, str) and zero_division == "warn"
            value = _mcc(y_true, y_pred) if plain else None
            if value is not None:
                return _result(name, value, {"zero_division": "warn"})
            m: MetricResult = _real(name)(y_true, y_pred, sample_weight=sample_weight, zero_division=zero_division)
            return m

        fn = mcc
    elif name == "brier_score":

        def brier_score(
            y_true: ArrayLike,
            y_prob: ArrayLike,
            *,
            labels: Optional[ArrayLike] = None,
            pos_label: Any = None,
            sample_weight: Optional[ArrayLike] = None,
        ) -> MetricResult:
            plain = labels is None and pos_label is None and sample_weight is None
            value = _brier(y_true, y_prob) if plain else None
            if value is not None:
                return _result(name, value)
            b: MetricResult = _real(name)(
                y_true, y_prob, labels=labels, pos_label=pos_label, sample_weight=sample_weight
            )
            return b

        fn = brier_score
    elif FAST[name] == _CLASSIFICATION:

        def averaged(
            y_true: ArrayLike,
            y_pred: ArrayLike,
            *,
            average: Optional[str] = "auto",
            labels: Optional[ArrayLike] = None,
            pos_label: Any = None,
            sample_weight: Optional[ArrayLike] = None,
            zero_division: ZeroDivision = "warn",
        ) -> MetricResult:
            plain = (
                average == "auto"
                and labels is None
                and pos_label is None
                and sample_weight is None
                and isinstance(zero_division, str)
                and zero_division == "warn"
            )
            value = _binary(name, y_true, y_pred) if plain else None
            if value is not None:
                return _result(name, value, dict(_BINARY_PARAMS))
            out: MetricResult = _real(name)(
                y_true,
                y_pred,
                average=average,
                labels=labels,
                pos_label=pos_label,
                sample_weight=sample_weight,
                zero_division=zero_division,
            )
            return out

        fn = averaged
    else:

        def regression(
            y_true: ArrayLike,
            y_pred: ArrayLike,
            *,
            sample_weight: Optional[ArrayLike] = None,
            multioutput: Multioutput = "uniform_average",
        ) -> MetricResult:
            plain = sample_weight is None and isinstance(multioutput, str) and multioutput == "uniform_average"
            value = _regression(name, y_true, y_pred) if plain else None
            if value is not None:
                return _result(name, value)
            res: MetricResult = _real(name)(y_true, y_pred, sample_weight=sample_weight, multioutput=multioutput)
            return res

        fn = regression
    fn.__name__ = fn.__qualname__ = name
    fn.__module__ = FAST[name]
    fn.__doc__ = _DOCS[name]
    return fn


_DOCS = {
    "accuracy": "Accuracy. For multilabel targets this is subset accuracy (all labels of a row must match).",
    "precision": "Precision (positive predictive value).",
    "recall": "Recall (sensitivity, true positive rate).",
    "specificity": (
        "Specificity (true negative rate). Per class, the class is treated as positive versus the rest."
    ),
    "f1": "F1 score.",
    "balanced_accuracy": (
        "Balanced accuracy. With ``adjusted=True`` chance performance scores 0 and perfect performance 1."
    ),
    "mcc": "Matthews correlation coefficient (Gorodkin's multiclass generalisation).",
    "brier_score": "Brier score.",
    "mae": "Mean absolute error.",
    "mse": "Mean squared error.",
    "rmse": "Root mean squared error (square root taken per output, then averaged).",
    "r2": "Coefficient of determination.",
}
