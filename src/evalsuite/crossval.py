"""Cross-validation results: a mean with an honest interval, and paired model comparison across folds.

Fold scores are not independent (the training sets overlap), so the plain t-interval over folds is too narrow
and the plain paired t-test finds differences that are not there. Given the training and test sizes, both use
Nadeau and Bengio's corrected variance, ``(1/J + n_test/n_train) s²`` over the ``J`` fold scores (also valid for
repeated k-fold, as Bouckaert and Frank showed). Without the sizes the uncorrected values are reported, marked
as such.

Module notes and examples: docs/modules.md#evalsuitecrossval.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ._special import _t_ppf, _t_sf
from .core.exceptions import InputValidationError
from .core.export import ReportMixin
from .core.options import as_float
from .core.types import ArrayLike
from .core.validation import check_finite, numeric, to_numpy

__all__ = ["CVSummary", "CVComparison", "cv_summary", "cv_compare"]

_REF = (
    "Nadeau C, Bengio Y. Inference for the generalization error. Machine Learning. 2003;52:239-281. "
    "Bouckaert RR, Frank E. Evaluating the replicability of significance tests for comparing learning "
    "algorithms. PAKDD. 2004:3-12."
)


def _scores(x: ArrayLike, name: str) -> np.ndarray:
    a = numeric(to_numpy(x, name, allow_2d=True), name).astype(np.float64).ravel()  # repeats × folds is fine
    check_finite(a, name)
    if a.size < 2:
        raise InputValidationError(f"{name} needs at least two fold scores; got {a.size}.")
    return a


def _factor(j: int, n_train: Optional[int], n_test: Optional[int]) -> tuple[float, bool]:
    """The variance multiplier: 1/J + n_test/n_train (corrected), or 1/J."""
    if (n_train is None) != (n_test is None):
        raise InputValidationError("Give both n_train and n_test (one fold's training and test sizes).")
    if n_train is None or n_test is None:
        return 1.0 / j, False
    for v, nm in ((n_train, "n_train"), (n_test, "n_test")):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise InputValidationError(f"{nm} must be a positive integer; got {v!r}.")
    return 1.0 / j + n_test / n_train, True


def _level(level: Any) -> float:
    lv = as_float(level, "level")
    if not 0 < lv < 1:
        raise InputValidationError(f"level must be in (0, 1); got {level}.")
    return lv


@dataclass(frozen=True, repr=False)
class CVSummary(ReportMixin):
    """Mean of the fold scores with a confidence interval (corrected when the sizes were given)."""

    estimate: float
    low: float
    high: float
    std: float
    n_folds: int
    level: float
    corrected: bool
    params: dict[str, Any] = field(default_factory=dict)

    def summary(self, *, digits: int = 4) -> str:
        how = "corrected resampled t" if self.corrected else "uncorrected t (too narrow: give n_train and n_test)"
        return (
            f"{self.estimate:.{digits}f} [{self.level:.0%} CI {self.low:.{digits}f}, {self.high:.{digits}f}] "
            f"over {self.n_folds} folds, sd {self.std:.{digits}f}; {how}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": self.estimate,
            "low": self.low,
            "high": self.high,
            "std": self.std,
            "n_folds": self.n_folds,
            "level": self.level,
            "corrected": self.corrected,
            "params": dict(self.params),
            "reference": _REF,
        }

    def to_html(self) -> str:
        return f"<p>{html.escape(self.summary())}</p>"


@dataclass(frozen=True, repr=False)
class CVComparison(ReportMixin):
    """Paired comparison of two models over the same folds: mean difference (a − b), its interval and p-value."""

    difference: float
    low: float
    high: float
    t: float
    p_value: float
    n_folds: int
    level: float
    corrected: bool
    names: tuple[str, str] = ("a", "b")
    params: dict[str, Any] = field(default_factory=dict)

    def verdict(self, *, alpha: float = 0.05) -> str:
        a, b = self.names
        if self.p_value < alpha:
            better, worse = (a, b) if self.difference > 0 else (b, a)
            return (
                f"{better} is better than {worse} by {abs(self.difference):.4g} on average over the folds "
                f"(p = {self.p_value:.3g})."
            )
        return f"No clear difference between {a} and {b} over the folds (p = {self.p_value:.3g})."

    def summary(self, *, digits: int = 4) -> str:
        a, b = self.names
        how = "corrected resampled t-test" if self.corrected else "uncorrected t-test (give n_train and n_test)"
        return (
            f"{a} − {b}: {self.difference:.{digits}f} [{self.level:.0%} CI {self.low:.{digits}f}, "
            f"{self.high:.{digits}f}], t = {self.t:.3f}, p = {self.p_value:.4g} over {self.n_folds} folds; {how}. "
            + self.verdict()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "difference": self.difference,
            "low": self.low,
            "high": self.high,
            "t": self.t,
            "p_value": self.p_value,
            "n_folds": self.n_folds,
            "level": self.level,
            "corrected": self.corrected,
            "names": list(self.names),
            "verdict": self.verdict(),
            "params": dict(self.params),
            "reference": _REF,
        }

    def to_html(self) -> str:
        return f"<p>{html.escape(self.summary())}</p>"


def cv_summary(
    scores: ArrayLike,
    *,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    level: float = 0.95,
) -> CVSummary:
    """Mean of cross-validation fold scores with a confidence interval. ``scores`` is one score per fold (or a
    repeats × folds array). With ``n_train`` and ``n_test`` (one fold's training and test sizes) the interval
    uses Nadeau and Bengio's corrected variance; without them the plain t-interval, which is too narrow."""
    s = _scores(scores, "scores")
    lv = _level(level)
    j = s.size
    factor, corrected = _factor(j, n_train, n_test)
    mean = float(np.mean(s))
    sd = float(np.std(s, ddof=1))
    half = _t_ppf(1 - (1 - lv) / 2, j - 1) * math.sqrt(factor) * sd
    return CVSummary(
        estimate=mean,
        low=mean - half,
        high=mean + half,
        std=sd,
        n_folds=j,
        level=lv,
        corrected=corrected,
        params={"n_train": n_train, "n_test": n_test},
    )


def cv_compare(
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    *,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    level: float = 0.95,
    names: tuple[str, str] = ("a", "b"),
) -> CVComparison:
    """Paired comparison of two models evaluated on the same folds (fold i of ``scores_a`` and ``scores_b`` used
    the same split): the corrected resampled t-test of Nadeau and Bengio with ``n_train`` and ``n_test``, the
    plain paired t-test without them. Positive differences mean model a scored higher."""
    a, b = _scores(scores_a, "scores_a"), _scores(scores_b, "scores_b")
    if a.size != b.size:
        raise InputValidationError(f"scores_a and scores_b need the same folds; got {a.size} and {b.size} scores.")
    if not (isinstance(names, (tuple, list)) and len(names) == 2 and all(isinstance(n, str) for n in names)):
        raise InputValidationError("names must be two strings.")
    lv = _level(level)
    d = a - b
    j = d.size
    factor, corrected = _factor(j, n_train, n_test)
    mean = float(np.mean(d))
    var = float(np.var(d, ddof=1))
    se = math.sqrt(factor * var)
    if se == 0:
        t = 0.0 if mean == 0 else math.copysign(math.inf, mean)
        p = 1.0 if mean == 0 else 0.0
        half = 0.0
    else:
        t = mean / se
        p = min(1.0, 2 * _t_sf(abs(t), j - 1))
        half = _t_ppf(1 - (1 - lv) / 2, j - 1) * se
    return CVComparison(
        difference=mean,
        low=mean - half,
        high=mean + half,
        t=t,
        p_value=p,
        n_folds=j,
        level=lv,
        corrected=corrected,
        names=(names[0], names[1]),
        params={"n_train": n_train, "n_test": n_test},
    )
