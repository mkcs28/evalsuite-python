"""Score-based binary metrics: operating points (FPR at a TPR, precision at a recall, recall at a precision),
out-of-distribution detection, and the credit-scoring and marketing summaries (KS statistic, Gini, lift).

Module notes and examples: docs/modules.md#evalsuiteclassificationscoring.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..core.exceptions import InputValidationError, MetricInputError
from ..core.options import as_float
from ..core.registry import metric
from ..core.result import MetricResult
from ..core.types import ArrayLike, FloatArray
from ..core.validation import check_consistent_length, check_finite, numeric, to_numpy, validate_sample_weight

__all__ = [
    "fpr_at_tpr",
    "precision_at_recall",
    "recall_at_precision",
    "ks_statistic",
    "gini",
    "lift_at_k",
]


def binary_scores(
    y_true: ArrayLike,
    y_score: ArrayLike,
    pos_label: Any,
    sample_weight: Optional[ArrayLike],
    name: str = "y_score",
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(y, score, weight)``: y as 0/1 (1 = ``pos_label``, by default the larger of the two labels), finite real
    scores of any range, and weights (ones when not given)."""
    yt = to_numpy(y_true, "y_true")
    sc = numeric(to_numpy(y_score, name), name).astype(np.float64)
    check_consistent_length(y_true=yt, **{name: sc})
    check_finite(sc, name)
    if yt.shape[0] == 0:
        raise InputValidationError("y_true is empty.")
    labels = np.unique(yt)
    if labels.size > 2:
        raise InputValidationError(f"y_true must be binary; found {labels.size} classes.")
    if pos_label is None:
        pos_label = labels[-1] if labels.size == 2 or labels[0] in (1, True) else 1
    y = (yt == pos_label).astype(np.float64)
    w = validate_sample_weight(sample_weight, yt.shape[0])
    return y, sc, (np.ones(yt.shape[0]) if w is None else w)


def _curve(y: FloatArray, s: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Cumulative weighted (false positives, true positives, threshold) at each distinct score, descending."""
    order = np.argsort(-s, kind="mergesort")
    s, y, w = s[order], y[order], w[order]
    idx = np.r_[np.flatnonzero(np.diff(s)), y.size - 1]
    tps = np.cumsum(y * w)[idx]
    fps = np.cumsum((1 - y) * w)[idx]
    return fps, tps, s[idx]


def top_k_mask(score: FloatArray, top: int, *, ties: str = "first") -> np.ndarray:
    """Boolean mask of the ``top`` highest scores, as a stable descending sort would pick them: among tied scores
    at the cut, the earliest (``ties="first"``) or the latest (``ties="last"``, a reversed ascending stable sort)
    in input order. Linear time (a partition, not a full sort)."""
    n = score.size
    if top >= n:
        full: np.ndarray = np.ones(n, dtype=bool)
        return full
    cut = np.partition(score, n - top)[n - top]  # the top-th largest value
    above = score > cut
    need = top - int(above.sum())
    at = np.flatnonzero(score == cut)
    chosen = at[:need] if ties == "first" else at[at.size - need :]
    mask: np.ndarray = above
    mask[chosen] = True
    return mask


def _both(tps: FloatArray, fps: FloatArray, what: str) -> None:
    if tps[-1] == 0 or fps[-1] == 0:
        missing = "positive" if tps[-1] == 0 else "negative"
        raise MetricInputError(f"{what} needs positive and negative examples; y_true has no {missing} ones.")


def _rate(v: float, name: str) -> float:
    r = as_float(v, name)
    if not 0.0 <= r <= 1.0:
        raise InputValidationError(f"{name} must be in [0, 1]; got {v!r}.")
    return r


@metric("classification")
def fpr_at_tpr(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    tpr: float = 0.95,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """False positive rate at the first threshold whose true positive rate reaches ``tpr`` (FPR@95TPR, the
    standard out-of-distribution detection figure with in-distribution as the positive class). Scores may be
    any real numbers, higher meaning more positive."""
    target = _rate(tpr, "tpr")
    y, s, w = binary_scores(y_true, y_score, pos_label, sample_weight)
    fps, tps, thr = _curve(y, s, w)
    _both(tps, fps, "FPR at TPR")
    t = np.r_[0.0, tps / tps[-1]]
    f = np.r_[0.0, fps / fps[-1]]
    i = int(np.searchsorted(t, target, side="left"))
    i = min(i, t.size - 1)
    threshold = float(np.r_[np.inf, thr][i])
    return MetricResult(
        "fpr_at_tpr", f"FPR at {target:g} TPR", float(f[i]), {"tpr": target, "threshold": threshold}
    )


@metric("classification")
def precision_at_recall(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    recall: float = 0.9,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Highest precision over the thresholds whose recall is at least ``recall``."""
    target = _rate(recall, "recall")
    y, s, w = binary_scores(y_true, y_score, pos_label, sample_weight)
    fps, tps, thr = _curve(y, s, w)
    if tps[-1] == 0:
        raise MetricInputError("Precision at recall needs positive examples; y_true has none.")
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    ok = rec >= target
    best = int(np.flatnonzero(ok)[np.argmax(prec[ok])])
    return MetricResult(
        "precision_at_recall",
        f"Precision at {target:g} recall",
        float(prec[best]),
        {"recall": target, "threshold": float(thr[best]), "achieved_recall": float(rec[best])},
    )


@metric("classification")
def recall_at_precision(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    precision: float = 0.9,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Highest recall over the thresholds whose precision is at least ``precision`` (0 when no threshold
    reaches it)."""
    target = _rate(precision, "precision")
    y, s, w = binary_scores(y_true, y_score, pos_label, sample_weight)
    fps, tps, thr = _curve(y, s, w)
    if tps[-1] == 0:
        raise MetricInputError("Recall at precision needs positive examples; y_true has none.")
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    ok = prec >= target
    if not ok.any():
        return MetricResult(
            "recall_at_precision", f"Recall at {target:g} precision", 0.0, {"precision": target, "threshold": None}
        )
    best = int(np.flatnonzero(ok)[np.argmax(rec[ok])])
    return MetricResult(
        "recall_at_precision",
        f"Recall at {target:g} precision",
        float(rec[best]),
        {"precision": target, "threshold": float(thr[best]), "achieved_precision": float(prec[best])},
    )


@metric("classification")
def ks_statistic(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Kolmogorov–Smirnov statistic between the score distributions of positives and negatives: the largest
    gap between their cumulative distributions (max |TPR − FPR| over thresholds), as ``scipy.stats.ks_2samp``."""
    y, s, w = binary_scores(y_true, y_score, pos_label, sample_weight)
    fps, tps, thr = _curve(y, s, w)
    _both(tps, fps, "The KS statistic")
    gap = np.abs(tps / tps[-1] - fps / fps[-1])
    i = int(np.argmax(gap))
    return MetricResult("ks_statistic", "KS statistic", float(gap[i]), {"threshold": float(thr[i])})


@metric("classification")
def gini(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
) -> MetricResult:
    """Gini coefficient (accuracy ratio) of a scorecard: 2 × ROC AUC − 1."""
    y, s, w = binary_scores(y_true, y_score, pos_label, sample_weight)
    fps, tps, _ = _curve(y, s, w)
    _both(tps, fps, "The Gini coefficient")
    auc = float(np.trapezoid(np.r_[0.0, tps / tps[-1]], np.r_[0.0, fps / fps[-1]]))
    return MetricResult("gini", "Gini", 2 * auc - 1, {"roc_auc": auc})


@metric("classification")
def lift_at_k(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    k: float = 0.1,
    pos_label: Any = None,
) -> MetricResult:
    """Lift in the top ``k`` of the population ranked by score: the positive rate among the top
    ``floor(k × n)`` examples (a float ``k`` in (0, 1]) or the top ``k`` examples (an integer), divided by the
    overall positive rate. Ties keep their input order."""
    y, s, _ = binary_scores(y_true, y_score, pos_label, None)
    n = y.size
    if isinstance(k, bool) or not isinstance(k, (int, float, np.integer, np.floating)):
        raise InputValidationError(f"k must be a fraction in (0, 1] or a positive count; got {k!r}.")
    if isinstance(k, (int, np.integer)) and k >= 1:
        if k > n:
            raise InputValidationError(f"k={k} is more than the {n} examples.")
        top = int(k)
    elif 0 < float(k) <= 1:
        top = int(n * float(k))
        if top == 0:
            raise InputValidationError(f"k={k} selects no examples out of {n}.")
    else:
        raise InputValidationError(f"k must be a fraction in (0, 1] or a positive count; got {k!r}.")
    base = float(y.mean())
    if base == 0:
        raise MetricInputError("Lift needs positive examples; y_true has none.")
    rate = float(y[top_k_mask(s, top)].mean())
    return MetricResult(
        "lift_at_k", "Lift", rate / base, {"k": k, "top": top, "top_rate": rate, "base_rate": base}
    )
