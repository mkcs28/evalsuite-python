"""Group-fairness metrics for binary decisions: demographic parity, equalized odds and equal opportunity, as
differences or ratios across the groups of a sensitive feature (as fairlearn computes them). For the full
per-group table, intervals and intersectional groups, use :func:`evalsuite.fairness_report`.

Module notes and examples: docs/modules.md#evalsuiteclassificationgroup_fairness.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Optional

import numpy as np

from ..core.exceptions import InputValidationError
from ..core.registry import metric
from ..core.result import MetricResult
from ..core.types import ArrayLike, FloatArray
from ..core.validation import check_consistent_length, to_numpy, validate_sample_weight

__all__ = [
    "demographic_parity_difference",
    "demographic_parity_ratio",
    "equalized_odds_difference",
    "equalized_odds_ratio",
    "equal_opportunity_difference",
    "equal_opportunity_ratio",
]

Method = Literal["between_groups", "to_overall"]
Agg = Literal["worst_case", "mean"]


def _prepare(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_features: Any,
    sample_weight: Optional[ArrayLike],
    pos_label: Any,
) -> tuple[FloatArray, FloatArray, list[np.ndarray], FloatArray]:
    yt = to_numpy(y_true, "y_true")
    yp = to_numpy(y_pred, "y_pred")
    g = to_numpy(sensitive_features, "sensitive_features", allow_2d=True)
    check_consistent_length(y_true=yt, y_pred=yp, sensitive_features=g)
    if yt.shape[0] == 0:
        raise InputValidationError("y_true is empty.")
    w = validate_sample_weight(sample_weight, yt.shape[0])
    if g.ndim == 2:  # several features: their combinations are the groups
        keys = [tuple(row) for row in g.tolist()]
        _, codes = np.unique(np.array([repr(k) for k in keys]), return_inverse=True)
    else:
        _, codes = np.unique(g, return_inverse=True)
    masks = [codes == c for c in range(int(codes.max()) + 1)]
    return (
        (yt == pos_label).astype(np.float64),
        (yp == pos_label).astype(np.float64),
        masks,
        np.ones(yt.shape[0]) if w is None else w,
    )


def _wmean(x: FloatArray, w: FloatArray) -> float:
    total = float(w.sum())
    return float((x * w).sum() / total) if total > 0 else 0.0


def _selection(y: FloatArray, p: FloatArray, w: FloatArray) -> float:
    return _wmean(p, w)


def _tpr(y: FloatArray, p: FloatArray, w: FloatArray) -> float:
    m = y == 1
    return _wmean(p[m], w[m])


def _fpr(y: FloatArray, p: FloatArray, w: FloatArray) -> float:
    m = y == 0
    return _wmean(p[m], w[m])


Rate = Callable[[FloatArray, FloatArray, FloatArray], float]


def _gap(
    rate: Rate, y: FloatArray, p: FloatArray, masks: list[np.ndarray], w: FloatArray, method: str, ratio: bool
) -> float:
    per = np.array([rate(y[m], p[m], w[m]) for m in masks])
    if method == "between_groups":
        lo, hi = float(per.min()), float(per.max())
        if not ratio:
            return hi - lo
        return lo / hi if hi > 0 else (1.0 if lo == hi else 0.0)
    if method != "to_overall":
        raise InputValidationError(f"method must be 'between_groups' or 'to_overall'; got {method!r}.")
    overall = rate(y, p, w)
    if not ratio:
        return float(np.max(np.abs(per - overall)))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.minimum(per / overall, overall / per)
    r = np.where(np.isnan(r), 1.0, r)  # 0 / 0: equal rates
    return float(r.min())


def _check_agg(agg: str) -> None:
    if agg not in ("worst_case", "mean"):
        raise InputValidationError(f"agg must be 'worst_case' or 'mean'; got {agg!r}.")


def _result(key: str, name: str, value: float, method: str, groups: int, **extra: Any) -> MetricResult:
    return MetricResult(key, name, value, {"method": method, "groups": groups, **extra})


@metric("classification")
def demographic_parity_difference(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    sensitive_features: Any,
    method: Method = "between_groups",
    pos_label: Any = 1,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Largest difference in selection rate (share predicted positive) between groups (``"between_groups"``) or
    from the overall rate (``"to_overall"``). 0 means parity."""
    y, p, masks, w = _prepare(y_true, y_pred, sensitive_features, sample_weight, pos_label)
    v = _gap(_selection, y, p, masks, w, method, False)
    return _result("demographic_parity_difference", "Demographic parity difference", v, method, len(masks))


@metric("classification")
def demographic_parity_ratio(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    sensitive_features: Any,
    method: Method = "between_groups",
    pos_label: Any = 1,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Smallest ratio of selection rates between groups (or to the overall rate). 1 means parity; the
    "four-fifths rule" flags values below 0.8."""
    y, p, masks, w = _prepare(y_true, y_pred, sensitive_features, sample_weight, pos_label)
    v = _gap(_selection, y, p, masks, w, method, True)
    return _result("demographic_parity_ratio", "Demographic parity ratio", v, method, len(masks))


def _odds(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_features: Any,
    method: str,
    agg: str,
    pos_label: Any,
    sample_weight: Optional[ArrayLike],
    ratio: bool,
) -> tuple[float, int, float, float]:
    _check_agg(agg)
    y, p, masks, w = _prepare(y_true, y_pred, sensitive_features, sample_weight, pos_label)
    t = _gap(_tpr, y, p, masks, w, method, ratio)
    f = _gap(_fpr, y, p, masks, w, method, ratio)
    worst = min(t, f) if ratio else max(t, f)
    v = (t + f) / 2 if agg == "mean" else worst
    return v, len(masks), t, f


@metric("classification")
def equalized_odds_difference(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    sensitive_features: Any,
    method: Method = "between_groups",
    agg: Agg = "worst_case",
    pos_label: Any = 1,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """The larger (``agg="worst_case"``) or the mean of the between-group differences in true positive rate and
    false positive rate. 0 means equalized odds."""
    v, k, t, f = _odds(y_true, y_pred, sensitive_features, method, agg, pos_label, sample_weight, False)
    return _result(
        "equalized_odds_difference", "Equalized odds difference", v, method, k, agg=agg, tpr_gap=t, fpr_gap=f
    )


@metric("classification")
def equalized_odds_ratio(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    sensitive_features: Any,
    method: Method = "between_groups",
    agg: Agg = "worst_case",
    pos_label: Any = 1,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """The smaller (``agg="worst_case"``) or the mean of the between-group ratios of true positive rate and of
    false positive rate. 1 means equalized odds."""
    v, k, t, f = _odds(y_true, y_pred, sensitive_features, method, agg, pos_label, sample_weight, True)
    return _result("equalized_odds_ratio", "Equalized odds ratio", v, method, k, agg=agg, tpr_ratio=t, fpr_ratio=f)


@metric("classification")
def equal_opportunity_difference(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    sensitive_features: Any,
    method: Method = "between_groups",
    pos_label: Any = 1,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Largest between-group difference in true positive rate (recall). 0 means equal opportunity."""
    y, p, masks, w = _prepare(y_true, y_pred, sensitive_features, sample_weight, pos_label)
    v = _gap(_tpr, y, p, masks, w, method, False)
    return _result("equal_opportunity_difference", "Equal opportunity difference", v, method, len(masks))


@metric("classification")
def equal_opportunity_ratio(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    sensitive_features: Any,
    method: Method = "between_groups",
    pos_label: Any = 1,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Smallest between-group ratio of true positive rates. 1 means equal opportunity."""
    y, p, masks, w = _prepare(y_true, y_pred, sensitive_features, sample_weight, pos_label)
    v = _gap(_tpr, y, p, masks, w, method, True)
    return _result("equal_opportunity_ratio", "Equal opportunity ratio", v, method, len(masks))
