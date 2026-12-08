"""Diagnostic-accuracy metrics for binary tests and risk models.

Module notes and examples: docs/modules.md#evalsuiteclinicalmetrics.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Optional

import numpy as np

from ..classification._common import positive_index
from ..core.context import ClassificationContext
from ..core.exceptions import InputValidationError, UndefinedMetricWarning, UnsupportedTaskError
from ..core.options import as_float
from ..core.registry import metric
from ..core.result import MetricResult
from ..core.types import ArrayLike, ZeroDivision
from ..core.validation import numeric, safe_divide, validate_zero_division

__all__ = [
    "diagnostic_odds_ratio",
    "lr_negative",
    "lr_positive",
    "net_benefit",
    "ppv",
    "sensitivity",
    "youden_j",
]

_C = "clinical"


def binary_counts(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> tuple[float, float, float, float]:
    """``(tp, fp, fn, tn)`` for the positive class (weighted if ``sample_weight`` is given)."""
    ctx = ClassificationContext(y_true, y_pred, sample_weight=sample_weight)
    if ctx.target_type not in ("binary",):
        raise UnsupportedTaskError(
            f"Diagnostic metrics are defined for binary outcomes; this target is {ctx.target_type}."
        )
    idx = positive_index(ctx, pos_label)
    if idx is None:
        return 0.0, 0.0, 0.0, float(ctx.total_weight)
    c = ctx.counts
    return tuple(float(c[k][idx]) for k in ("tp", "fp", "fn", "tn"))  # type: ignore[return-value]


def _ratio(num: float, den: float, what: str) -> float:
    if den != 0:
        return num / den
    value = math.inf if num > 0 else math.nan
    warnings.warn(
        f"{what} is {'infinite' if num > 0 else 'undefined (0/0)'} for this input because its denominator is "
        "zero; returning " + ("inf." if num > 0 else "NaN."),
        UndefinedMetricWarning,
        stacklevel=3,
    )
    return value


def _params(pos_label: Any) -> dict[str, Any]:
    return {"pos_label": 1 if pos_label is None else pos_label}


@metric("clinical")
def sensitivity(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    zero_division: ZeroDivision = "warn",
) -> MetricResult:
    """Sensitivity (recall of the positive class)."""
    tp, _fp, fn, _tn = binary_counts(y_true, y_pred, pos_label=pos_label, sample_weight=sample_weight)
    zd = validate_zero_division(zero_division)
    value = float(safe_divide(tp, tp + fn, zero_division=zd, metric="Sensitivity"))
    return MetricResult(
        "sensitivity", "Sensitivity", value, {**_params(pos_label), "zero_division": zero_division}
    )


@metric("clinical")
def ppv(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    zero_division: ZeroDivision = "warn",
) -> MetricResult:
    """Positive predictive value (precision of the positive class)."""
    tp, fp, _fn, _tn = binary_counts(y_true, y_pred, pos_label=pos_label, sample_weight=sample_weight)
    zd = validate_zero_division(zero_division)
    value = float(safe_divide(tp, tp + fp, zero_division=zd, metric="PPV"))
    return MetricResult("ppv", "PPV", value, {**_params(pos_label), "zero_division": zero_division})


def _sens_spec(tp: float, fp: float, fn: float, tn: float) -> tuple[float, float]:
    sens = tp / (tp + fn) if tp + fn else math.nan
    spec = tn / (tn + fp) if tn + fp else math.nan
    return sens, spec


def _need_both_classes(tp: float, fp: float, fn: float, tn: float, what: str) -> None:
    if tp + fn == 0 or tn + fp == 0:
        raise InputValidationError(
            f"{what} needs both people with and without the condition in y_true; "
            f"got {tp + fn:g} positive and {tn + fp:g} negative."
        )


@metric("clinical")
def lr_positive(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Positive likelihood ratio. ``inf`` (with a warning) when specificity is 1 and sensitivity > 0."""
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label=pos_label, sample_weight=sample_weight)
    _need_both_classes(tp, fp, fn, tn, "LR+")
    sens, spec = _sens_spec(tp, fp, fn, tn)
    return MetricResult("lr_positive", "LR+", _ratio(sens, 1 - spec, "LR+"), _params(pos_label))


@metric("clinical")
def lr_negative(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Negative likelihood ratio. ``inf`` (with a warning) when specificity is 0 and sensitivity < 1."""
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label=pos_label, sample_weight=sample_weight)
    _need_both_classes(tp, fp, fn, tn, "LR−")
    sens, spec = _sens_spec(tp, fp, fn, tn)
    return MetricResult("lr_negative", "LR−", _ratio(1 - sens, spec, "LR−"), _params(pos_label))


@metric("clinical")
def diagnostic_odds_ratio(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    correction: float = 0.0,
) -> MetricResult:
    """Diagnostic odds ratio. ``correction=0.5`` adds 0.5 to every cell when any cell is zero (Haldane–Anscombe),
    which keeps the estimate finite; the default 0 reports ``inf`` or NaN with a warning instead."""
    correction = as_float(correction, "correction", finite=False)
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label=pos_label, sample_weight=sample_weight)
    _need_both_classes(tp, fp, fn, tn, "The diagnostic odds ratio")
    if correction < 0:
        raise InputValidationError("correction must be 0 or positive (0.5 is the usual choice).")
    applied = bool(correction) and min(tp, fp, fn, tn) == 0
    if applied:
        tp, fp, fn, tn = (v + correction for v in (tp, fp, fn, tn))
    value = _ratio(tp * tn, fp * fn, "The diagnostic odds ratio")
    return MetricResult(
        "diagnostic_odds_ratio",
        "DOR",
        value,
        {**_params(pos_label), "correction": correction, "correction_applied": applied},
    )


@metric("clinical")
def youden_j(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Youden's J statistic (informedness) for a binary test."""
    tp, fp, fn, tn = binary_counts(y_true, y_pred, pos_label=pos_label, sample_weight=sample_weight)
    _need_both_classes(tp, fp, fn, tn, "Youden's J")
    sens, spec = _sens_spec(tp, fp, fn, tn)
    return MetricResult("youden_j", "Youden's J", sens + spec - 1, _params(pos_label))


def _binary_risk(
    y_true: ArrayLike, y_prob: ArrayLike, pos_label: Any, sample_weight: Optional[ArrayLike]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ctx = ClassificationContext(y_true, None, y_prob=y_prob, sample_weight=sample_weight)
    if ctx.target_type != "binary":
        raise UnsupportedTaskError("Decision curves are defined for binary outcomes.")
    idx = positive_index(ctx, pos_label)
    pos = ctx.labels[idx] if idx is not None else None
    y = (ctx.y_true == pos).astype(np.float64) if pos is not None else np.zeros(ctx.n)
    return y, np.asarray(ctx.y_prob, dtype=np.float64), np.asarray(ctx.weights, dtype=np.float64)


def _check_thresholds(t: ArrayLike) -> np.ndarray:
    arr = np.atleast_1d(numeric(t, "thresholds"))
    if arr.ndim != 1 or arr.size == 0 or np.any(~np.isfinite(arr)) or np.any((arr <= 0) | (arr >= 1)):
        raise InputValidationError("Threshold probabilities must be strictly between 0 and 1.")
    return arr


def net_benefit_curve(
    y: np.ndarray, p: np.ndarray, w: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Net benefit of the model and of treating everyone at each threshold (treat when risk ≥ threshold).

    Sorting once and using cumulative sums makes this O((n + k) log n) for k thresholds and O(n) memory."""
    n = w.sum()
    if p.shape[0] > 4 * thresholds.shape[0] and np.all(w == 1.0):
        # Unweighted: TP and FP are whole numbers, so counting who is at or above each threshold (no sort)
        # gives exactly the sums the sorted path below accumulates.
        ts = np.sort(thresholds)
        k = thresholds.shape[0]
        from .._native import array_view, core

        if core is not None:
            pc, yc, tc = (array_view(a, np.float64) for a in (p, y, ts))
            all_c, pos_c = core.threshold_buckets(pc[1], yc[1], tc[1])
            all_in, pos_in = np.asarray(all_c, dtype=np.float64), np.asarray(pos_c, dtype=np.float64)
        else:
            bucket = np.searchsorted(ts, p, side="right")  # how many sorted thresholds are ≤ each risk
            pos_in = np.bincount(bucket, weights=y, minlength=k + 1)
            all_in = np.bincount(bucket, minlength=k + 1).astype(np.float64)
        # risk ≥ ts[j] exactly when bucket > j: suffix sums from the top bucket down
        pos_ge = np.cumsum(pos_in[::-1])[::-1][1:]
        all_ge = np.cumsum(all_in[::-1])[::-1][1:]
        back = np.argsort(np.argsort(thresholds, kind="stable"), kind="stable")
        tp_s, fp_s = pos_ge[back], (all_ge - pos_ge)[back]
        odds = thresholds / (1 - thresholds)
        model = tp_s / n - fp_s / n * odds
        prevalence = float(np.sum(y) / n)
        treat_all = prevalence - (1 - prevalence) * odds
        return model, treat_all
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    wy = (w * y)[order]
    w0 = (w * (1 - y))[order]
    # cumulative weight of observations strictly below each cut point, from the low-risk end
    below_pos = np.concatenate([[0.0], np.cumsum(wy)])
    below_neg = np.concatenate([[0.0], np.cumsum(w0)])
    k = np.searchsorted(p_sorted, thresholds, side="left")
    tp = below_pos[-1] - below_pos[k]
    fp = below_neg[-1] - below_neg[k]
    odds = thresholds / (1 - thresholds)
    model = tp / n - fp / n * odds
    prevalence = float(below_pos[-1] / n)
    treat_all = prevalence - (1 - prevalence) * odds
    return model, treat_all


@metric("clinical")
def net_benefit(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    threshold: float,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Net benefit at one threshold probability (treat when predicted risk ≥ threshold)."""
    threshold = as_float(threshold, "threshold", finite=False)
    y, p, w = _binary_risk(y_true, y_prob, pos_label, sample_weight)
    t = _check_thresholds(threshold)
    if t.size != 1:
        raise InputValidationError("threshold must be a single probability; use decision_curve() for many.")
    # one threshold: a single pass, no sort (net_benefit_curve sorts once for many thresholds)
    treat = p >= t[0]
    n = w.sum()
    tp = float(np.sum(w * y, where=treat))
    fp = float(np.sum(w * (1 - y), where=treat))
    value = float(tp / n - fp / n * float(t[0] / (1 - t[0])))
    return MetricResult("net_benefit", "Net benefit", value, {**_params(pos_label), "threshold": float(t[0])})
