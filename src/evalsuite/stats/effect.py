"""Effect sizes and multiple-comparison correction."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .. import _special as special
from .._native import array_view, core
from ..core.exceptions import InputValidationError, StatisticalTestError
from ..core.types import ArrayLike
from ..core.validation import check_finite, numeric, to_numpy

__all__ = ["adjust_pvalues", "cliffs_delta", "cohens_d", "cramers_v", "hedges_g"]


def _samples(a: ArrayLike, b: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = numeric(to_numpy(a, "a"), "a").copy()
    y = numeric(to_numpy(b, "b"), "b").copy()
    check_finite(x, "a")
    check_finite(y, "b")
    return x, y


def cohens_d(a: ArrayLike, b: ArrayLike, *, paired: bool = False) -> float:
    """Cohen's d for mean(a) − mean(b).

    Independent samples: difference over the pooled standard deviation. ``paired=True``: mean difference over
    the standard deviation of the differences (d_z), for per-fold or per-subject scores of two models.

    Reference: Cohen J. Statistical Power Analysis for the Behavioral Sciences. 2nd ed. Erlbaum; 1988.
    Lakens D. Calculating and reporting effect sizes. Front Psychol. 2013;4:863.
    """
    x, y = _samples(a, b)
    if paired:
        if x.shape != y.shape:
            raise InputValidationError("Paired samples must have the same length.")
        d = x - y
        if d.shape[0] < 2:
            raise StatisticalTestError("Cohen's d needs at least two pairs.")
        sd = d.std(ddof=1)
        if sd == 0:
            raise StatisticalTestError("Cohen's d is undefined: the paired differences are all identical.")
        return float(d.mean() / sd)
    n1, n2 = x.shape[0], y.shape[0]
    if n1 < 2 or n2 < 2:
        raise StatisticalTestError("Cohen's d needs at least two observations per group.")
    pooled = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    if pooled == 0:
        raise StatisticalTestError("Cohen's d is undefined: both groups have zero variance.")
    return float((x.mean() - y.mean()) / pooled)


def hedges_g(a: ArrayLike, b: ArrayLike, *, paired: bool = False) -> float:
    """Hedges' g: Cohen's d with the exact small-sample bias correction J(df) = Γ(df/2) / (√(df/2) Γ((df−1)/2)).

    Reference: Hedges LV. Distribution theory for Glass's estimator of effect size and related estimators.
    J Educ Stat. 1981;6(2):107-128.
    """
    x, y = _samples(a, b)
    df = (x.shape[0] - 1) if paired else (x.shape[0] + y.shape[0] - 2)
    if df < 2:
        raise StatisticalTestError("Hedges' g needs at least three observations.")
    j = np.exp(special.gammaln(df / 2) - special.gammaln((df - 1) / 2)) / np.sqrt(df / 2)
    return float(j * cohens_d(a, b, paired=paired))


def cliffs_delta(a: ArrayLike, b: ArrayLike) -> float:
    """Cliff's delta: P(a > b) − P(a < b) over all pairs; a non-parametric effect size in [−1, 1].

    Computed in O((n + m) log m). Reference: Cliff N. Dominance statistics: ordinal analyses to answer ordinal
    questions. Psychol Bull. 1993;114(3):494-509.
    """
    x, y = _samples(a, b)
    ys, xs = np.sort(y), np.sort(x)  # sorted queries make the searches cache-friendly (same counts)
    less = np.searchsorted(ys, xs, side="left")  # y values below each x
    greater = y.shape[0] - np.searchsorted(ys, xs, side="right")  # y values above each x
    return float((less.sum() - greater.sum()) / (x.shape[0] * y.shape[0]))


def cramers_v(table: ArrayLike, *, bias_correction: bool = False) -> float:
    """Cramér's V for an r × c contingency table: √(χ² / (n · (min(r, c) − 1))), from the uncorrected
    Pearson χ². ``bias_correction=True`` applies Bergsma's correction, which reduces the upward bias in small
    samples.

    References: Cramér H. Mathematical Methods of Statistics. Princeton; 1946. Bergsma W. A bias-correction for
    Cramér's V and Tschuprow's T. J Korean Stat Soc. 2013;42(3):323-328.
    """
    t = numeric(table, "table")
    if t.ndim != 2 or min(t.shape) < 2:
        raise InputValidationError("Give a contingency table with at least 2 rows and 2 columns.")
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise InputValidationError("Contingency table counts must be finite and non-negative.")
    if np.any(t.sum(axis=0) == 0) or np.any(t.sum(axis=1) == 0):
        raise StatisticalTestError("Cramér's V is undefined when a row or column total is zero.")
    n = t.sum()
    rows, cols = t.sum(axis=1), t.sum(axis=0)
    expected = np.outer(rows, cols) / n
    dev = t - expected
    chi2 = float(np.sum(dev * dev / expected))  # uncorrected Pearson χ², as scipy.stats.chi2_contingency
    r, k = t.shape
    if not bias_correction:
        return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))
    if n < 2:
        raise StatisticalTestError("The bias-corrected Cramér's V needs at least two observations.")
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    denom = min(rc - 1, kc - 1)
    if denom <= 0:
        raise StatisticalTestError("The bias-corrected Cramér's V is undefined for this table size.")
    return float(np.sqrt(phi2 / denom))


def adjust_pvalues(
    p_values: ArrayLike, *, method: Literal["bonferroni", "holm", "hochberg", "bh", "by"] = "holm"
) -> NDArray[np.float64]:
    """Adjust p-values for multiple comparisons (same order as the input).

    ``"holm"`` (default; controls the family-wise error rate, uniformly more powerful than Bonferroni),
    ``"bonferroni"``, ``"hochberg"`` (step-up; controls the family-wise error rate under independence or
    positive dependence, more powerful than Holm), ``"bh"`` (Benjamini-Hochberg false discovery rate) or
    ``"by"`` (Benjamini-Yekutieli, FDR under arbitrary dependence).

    References: Holm S. Scand J Stat. 1979;6(2):65-70. Hochberg Y. Biometrika. 1988;75(4):800-802.
    Benjamini Y, Hochberg Y. J R Stat Soc B. 1995;57(1):289-300. Benjamini Y, Yekutieli D. Ann Stat.
    2001;29(4):1165-1188.
    """
    p = numeric(to_numpy(p_values, "p_values"), "p_values")
    check_finite(p, "p_values")
    if float(np.min(p)) < 0 or float(np.max(p)) > 1:
        raise InputValidationError("p-values must be between 0 and 1.")
    m = p.shape[0]
    if not p.all():
        p = p + 0.0  # -0.0 becomes 0.0, so the compiled and NumPy paths agree on its sign
    if method == "bonferroni":  # no ranking needed
        bonf: NDArray[np.float64] = np.minimum(p * m, 1.0)
        return bonf
    order = np.argsort(p)  # ties get the same adjusted value whatever their order
    ranked = p[order]
    if method in ("holm", "hochberg"):
        scaled = ranked * (m - np.arange(m))
    elif method in ("bh", "by"):
        factor = np.sum(1.0 / np.arange(1, m + 1)) if method == "by" else 1.0
        scaled = ranked * m * factor / np.arange(1, m + 1)
    else:
        raise InputValidationError("method must be 'holm', 'bonferroni', 'hochberg', 'bh' or 'by'.")
    step_up = method != "holm"
    c = core
    if c is not None:  # running max / min, cap and scatter in one pass (exact, so identical to NumPy below)
        _, sv = array_view(scaled, np.float64)
        _, ov = array_view(order, np.int64)
        fast: NDArray[np.float64] = np.frombuffer(c.step_adjust(sv, ov, step_up), dtype=np.float64).copy()
        return fast
    if step_up:
        adj = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1)
    else:
        adj = np.minimum(np.maximum.accumulate(scaled), 1)
    out = np.empty(m)
    out[order] = adj
    return out
