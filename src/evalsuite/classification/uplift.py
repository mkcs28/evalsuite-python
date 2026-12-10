"""Uplift (treatment-effect) model evaluation: Qini and uplift curves, their normalised areas, and uplift in the
top k, as scikit-uplift computes them.

Module notes and examples: docs/modules.md#evalsuiteclassificationuplift.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ..core.exceptions import InputValidationError, MetricInputError
from ..core.registry import metric
from ..core.result import MetricResult
from ..core.types import ArrayLike, FloatArray
from ..core.validation import check_consistent_length, check_finite, numeric, to_numpy
from .scoring import top_k_mask

__all__ = ["qini_auc", "uplift_auc", "uplift_at_k", "qini_curve", "uplift_curve"]


def _inputs(
    y_true: ArrayLike, uplift: ArrayLike, treatment: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    y = to_numpy(y_true, "y_true")
    u = numeric(to_numpy(uplift, "uplift"), "uplift").astype(np.float64)
    t = to_numpy(treatment, "treatment")
    check_consistent_length(y_true=y, uplift=u, treatment=t)
    check_finite(u, "uplift")
    for arr, name in ((y, "y_true"), (t, "treatment")):
        if arr.shape[0] == 0:
            raise InputValidationError(f"{name} is empty.")
        if not np.isin(arr, (0, 1)).all():
            raise InputValidationError(f"{name} must hold only 0 and 1.")
    if np.unique(t).size < 2:
        raise MetricInputError("Uplift metrics need both treated (1) and control (0) examples.")
    return y.astype(np.float64), u, t.astype(np.float64)


def _cumulative(y: FloatArray, u: FloatArray, t: FloatArray) -> tuple[Any, Any, Any, Any, Any]:
    order = np.argsort(u, kind="mergesort")[::-1]
    y, u, t = y[order], u[order], t[order]
    idx = np.r_[np.where(np.diff(u))[0], u.size - 1]
    n_t = np.cumsum(t)[idx]
    y_t = np.cumsum(y * t)[idx]
    y_c = np.cumsum(y * (1 - t))[idx]
    n_all = idx + 1
    return n_all, n_t, n_all - n_t, y_t, y_c


def _start_at_zero(x: Any, v: Any) -> tuple[FloatArray, FloatArray]:
    if x.size == 0 or v[0] != 0 or x[0] != 0:
        x, v = np.r_[0, x], np.r_[0, v]
    return np.asarray(x, dtype=np.float64), np.asarray(v, dtype=np.float64)


def _uplift_points(y: FloatArray, u: FloatArray, t: FloatArray) -> tuple[FloatArray, FloatArray]:
    n_all, n_t, n_c, y_t, y_c = _cumulative(y, u, t)
    rt = np.divide(y_t, n_t, out=np.zeros_like(y_t), where=n_t != 0)
    rc = np.divide(y_c, n_c, out=np.zeros_like(y_c), where=n_c != 0)
    return _start_at_zero(n_all, (rt - rc) * n_all)


def _qini_points(y: FloatArray, u: FloatArray, t: FloatArray) -> tuple[FloatArray, FloatArray]:
    n_all, n_t, n_c, y_t, y_c = _cumulative(y, u, t)
    n_c_f = n_c.astype(np.float64)
    ratio = np.divide(n_t, n_c_f, out=np.zeros_like(n_t), where=n_c != 0)
    return _start_at_zero(n_all, y_t - y_c * ratio)


def _area(x: FloatArray, v: FloatArray) -> float:
    return float(np.trapezoid(v, x))


def _normalised(actual: tuple[FloatArray, FloatArray], perfect: tuple[FloatArray, FloatArray]) -> float:
    xp, vp = perfect
    base = _area(np.array([0.0, xp[-1]]), np.array([0.0, vp[-1]]))
    best = _area(xp, vp) - base
    if best == 0:
        raise MetricInputError("The perfect curve has no area above the random one, so the score is undefined.")
    return (_area(*actual) - base) / best


def uplift_curve(y_true: ArrayLike, uplift: ArrayLike, treatment: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Uplift curve: ``(number targeted, uplift × number targeted)`` at each distinct predicted uplift, from
    (0, 0)."""
    return _uplift_points(*_inputs(y_true, uplift, treatment))


def qini_curve(y_true: ArrayLike, uplift: ArrayLike, treatment: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Qini curve: ``(number targeted, incremental responders)`` at each distinct predicted uplift, from (0, 0)."""
    return _qini_points(*_inputs(y_true, uplift, treatment))


@metric("classification")
def uplift_auc(y_true: ArrayLike, uplift: ArrayLike, treatment: ArrayLike) -> MetricResult:
    """Area under the uplift curve above the random line, divided by that of the perfect model (as
    ``sklift.metrics.uplift_auc_score``)."""
    y, u, t = _inputs(y_true, uplift, treatment)
    cr = np.sum((y == 1) & (t == 0))
    tn = np.sum((y == 0) & (t == 1))
    perfect = 2 * (y == t) + (y if cr > tn else t)
    value = _normalised(_uplift_points(y, u, t), _uplift_points(y, perfect.astype(np.float64), t))
    return MetricResult("uplift_auc", "Uplift AUC", value, {})


@metric("classification")
def qini_auc(
    y_true: ArrayLike, uplift: ArrayLike, treatment: ArrayLike, *, negative_effect: bool = True
) -> MetricResult:
    """Qini coefficient: area under the Qini curve above the random line, divided by that of the perfect model
    (as ``sklift.metrics.qini_auc_score``). ``negative_effect=False`` uses the perfect curve without
    negative effects (Radcliffe's original)."""
    if not isinstance(negative_effect, bool):
        raise InputValidationError(f"negative_effect must be True or False; got {negative_effect!r}.")
    y, u, t = _inputs(y_true, uplift, treatment)
    if negative_effect:
        perfect = _qini_points(y, y * t - y * (1 - t), t)
    else:
        treated, control = y[t == 1], y[t == 0]
        r = treated.sum() - len(treated) * control.sum() / len(control)
        if r <= 0:
            raise MetricInputError(
                "negative_effect=False needs a positive overall treatment effect; it is not positive here."
            )
        perfect = (np.array([0.0, r, float(y.size)]), np.array([0.0, r, r]))
    value = _normalised(_qini_points(y, u, t), perfect)
    return MetricResult("qini_auc", "Qini coefficient", value, {"negative_effect": negative_effect})


@metric("classification")
def uplift_at_k(
    y_true: ArrayLike,
    uplift: ArrayLike,
    treatment: ArrayLike,
    *,
    k: float = 0.3,
    strategy: Literal["overall", "by_group"] = "overall",
) -> MetricResult:
    """Response rate of treated minus control among the top ``k`` by predicted uplift (as
    ``sklift.metrics.uplift_at_k``): ``"overall"`` takes the top k of everyone, ``"by_group"`` the top k of each
    group. ``k`` is a fraction in (0, 1) or a count."""
    if strategy not in ("overall", "by_group"):
        raise InputValidationError(f"strategy must be 'overall' or 'by_group'; got {strategy!r}.")
    y, u, t = _inputs(y_true, uplift, treatment)
    n = y.size
    is_int = isinstance(k, (int, np.integer)) and not isinstance(k, bool)
    if not (is_int and 0 < k < n) and not (isinstance(k, (float, np.floating)) and 0 < k < 1):
        raise InputValidationError(f"k must be a fraction in (0, 1) or a count below {n}; got {k!r}.")
    if strategy == "overall":
        size = int(k) if is_int else int(n * float(k))
        pick = top_k_mask(u, size, ties="last")  # as scikit-uplift's reversed stable sort
        yk, tk = y[pick], t[pick]
        if not (tk == 0).any() or not (tk == 1).any():
            raise MetricInputError(f"The top k={k} holds only one group; use another k or strategy='by_group'.")
        value = float(yk[tk == 1].mean() - yk[tk == 0].mean())
    else:
        n_c, n_t = int((t == 0).sum()), int((t == 1).sum())
        size_c = int(k) if is_int else int(n_c * float(k))
        size_t = int(k) if is_int else int(n_t * float(k))
        if size_c == 0 or size_t == 0:
            raise MetricInputError(f"k={k} selects no examples from one of the groups.")
        if size_c > n_c or size_t > n_t:
            raise InputValidationError(f"k={k} is more than the examples in one of the groups.")
        treated, control = t == 1, t == 0
        top_t = y[treated][top_k_mask(u[treated], size_t, ties="last")]
        top_c = y[control][top_k_mask(u[control], size_c, ties="last")]
        value = float(top_t.mean() - top_c.mean())
    return MetricResult("uplift_at_k", "Uplift at k", value, {"k": k, "strategy": strategy})
