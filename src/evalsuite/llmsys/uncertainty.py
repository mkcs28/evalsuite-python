"""Calibration and uncertainty for LLM answers (v0.5.0).

Module notes and examples: docs/modules.md#evalsuitellmsysuncertainty.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.exceptions import InputValidationError
from ..core.options import as_float, as_int
from ..core.registry import metric
from ..core.result import MetricResult
from ._common import bools, floats, same_length

__all__ = [
    "adaptive_calibration_error",
    "aurc",
    "confidence_accuracy_correlation",
    "coverage_at_risk",
    "risk_at_coverage",
    "risk_coverage_curve",
    "selective_risk",
]

_C = "uncertainty"


def _inputs(correct: Any, confidence: Any) -> tuple[np.ndarray, np.ndarray]:
    c = bools(correct, "correct")
    p = floats(confidence, "confidence", lo=0, hi=1)
    same_length(("correct", c), ("confidence", p))
    return c, p


def risk_coverage_curve(correct: Any, confidence: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(coverage, selective risk, confidence threshold) when answering the k most confident questions, for
    k = 1..n. Tied confidences are kept together (the curve only has points between distinct values)."""
    c, p = _inputs(correct, confidence)
    order = np.argsort(-p, kind="mergesort")
    err = (~c[order]).astype(float)
    ps = p[order]
    k = np.arange(1, c.size + 1)
    risk = np.cumsum(err) / k
    last = np.r_[ps[1:] != ps[:-1], True]  # end of each block of tied confidences
    return k[last] / c.size, risk[last], ps[last]


@metric("uncertainty")
def adaptive_calibration_error(correct: Any, confidence: Any, *, n_bins: int = 15) -> MetricResult:
    n_bins = as_int(n_bins, "n_bins", minimum=1, maximum=1_000_000)
    c, p = _inputs(correct, confidence)
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise InputValidationError("n_bins must be a positive integer.")
    r = min(n_bins, c.size)
    order = np.argsort(p, kind="mergesort")
    gaps = [abs(c[idx].mean() - p[idx].mean()) for idx in np.array_split(order, r)]
    return MetricResult(
        "adaptive_calibration_error", "Adaptive calibration error", float(np.mean(gaps)), {"n_bins": r}
    )


@metric("uncertainty")
def selective_risk(correct: Any, confidence: Any, *, coverage: float = 0.8) -> MetricResult:
    coverage = as_float(coverage, "coverage", finite=False)
    if not 0 < coverage <= 1:
        raise InputValidationError("coverage must be in (0, 1].")
    c, p = _inputs(correct, confidence)
    k = int(np.ceil(coverage * c.size))
    order = np.argsort(-p, kind="mergesort")
    risk = float((~c[order[:k]]).mean())
    return MetricResult(
        "selective_risk",
        "Selective risk",
        risk,
        {"coverage": k / c.size, "threshold": float(p[order[k - 1]]), "full_coverage_risk": float((~c).mean())},
    )


@metric("uncertainty")
def aurc(correct: Any, confidence: Any) -> MetricResult:
    c, p = _inputs(correct, confidence)
    order = np.argsort(-p, kind="mergesort")
    n = c.size
    k = np.arange(1, n + 1)
    value = float(np.mean(np.cumsum(~c[order]) / k))
    errors = int((~c).sum())
    optimal_curve = np.maximum(0, k - (n - errors)) / k
    opt = float(np.mean(optimal_curve))
    return MetricResult("aurc", "AURC", value, {"e_aurc": value - opt, "optimal_aurc": opt, "n": n})


@metric("uncertainty")
def risk_at_coverage(correct: Any, confidence: Any, *, coverage: float = 0.8) -> MetricResult:
    coverage = as_float(coverage, "coverage", finite=False)
    if not 0 < coverage <= 1:
        raise InputValidationError("coverage must be in (0, 1].")
    cov, risk, thr = risk_coverage_curve(correct, confidence)
    i = int(np.searchsorted(cov, coverage - 1e-12))
    return MetricResult(
        "risk_at_coverage",
        "Risk at coverage",
        float(risk[i]),
        {"target_coverage": coverage, "achieved_coverage": float(cov[i]), "threshold": float(thr[i])},
    )


@metric("uncertainty")
def coverage_at_risk(correct: Any, confidence: Any, *, risk: float = 0.05) -> MetricResult:
    risk = as_float(risk, "risk", finite=False)
    if not 0 <= risk < 1:
        raise InputValidationError("risk must be in [0, 1).")
    cov, r, thr = risk_coverage_curve(correct, confidence)
    ok = np.flatnonzero(r <= risk + 1e-12)
    if ok.size == 0:
        return MetricResult("coverage_at_risk", "Coverage at risk", 0.0, {"target_risk": risk, "threshold": None})
    i = int(ok[-1])
    return MetricResult(
        "coverage_at_risk",
        "Coverage at risk",
        float(cov[i]),
        {"target_risk": risk, "achieved_risk": float(r[i]), "threshold": float(thr[i])},
    )


@metric("uncertainty")
def confidence_accuracy_correlation(correct: Any, confidence: Any) -> MetricResult:
    from .. import _stats as stats

    c, p = _inputs(correct, confidence)
    if c.all() or not c.any():
        raise InputValidationError("Need both correct and incorrect answers.")
    ranks = stats.rankdata(p)
    n1 = int(c.sum())
    auroc = float((ranks[c].sum() - n1 * (n1 + 1) / 2) / (n1 * (c.size - n1)))
    if np.ptp(p) == 0:
        pb = sp = float("nan")
    else:
        cf = c.astype(float)
        pb = float(np.corrcoef(cf, p)[0, 1])
        # Spearman = Pearson correlation of average ranks; the ranks of p are already computed
        n0 = c.size - n1
        rc = np.where(c, n0 + (n1 + 1) / 2, (n0 + 1) / 2)
        sp = float(np.corrcoef(rc, ranks)[0, 1])
    return MetricResult(
        "confidence_accuracy_correlation",
        "Confidence–accuracy AUROC",
        auroc,
        {"point_biserial": pb, "spearman": sp, "accuracy": float(c.mean()), "mean_confidence": float(p.mean())},
    )
