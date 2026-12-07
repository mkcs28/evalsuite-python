"""Conformal prediction: prediction sets and intervals with a finite-sample coverage guarantee.

>>> import evalsuite as es
>>> sets = es.conformal_classification(y_cal, p_cal, p_test, alpha=0.1)            # 90% prediction sets
>>> sets.sets[0], sets.mean_size
>>> es.conformal_classification(y_cal, p_cal, p_test, y_test=y_test).coverage      # check on labelled data
>>> iv = es.conformal_regression(y_cal, yhat_cal, yhat_test, alpha=0.1)            # 90% intervals
>>> iv.lower, iv.upper

Split conformal prediction (Vovk et al. 2005; Lei et al. 2018; Angelopoulos & Bates 2023): a held-out calibration
set gives the score threshold q̂ = the ⌈(n + 1)(1 − α)⌉-th smallest calibration score, and for a new exchangeable
example P(y ∈ set) ≥ 1 − α, whatever the model. Classification scores: ``"lac"`` (1 − probability of the true
class; smallest sets), ``"aps"`` (adaptive prediction sets, Romano et al. 2020; sets that grow with uncertainty)
and ``"raps"`` (regularised APS, Angelopoulos et al. 2021). Regression: ``"absolute"`` residuals, ``"normalized"``
residuals divided by a per-example scale (e.g. a predicted SD) and ``"cqr"`` (conformalized quantile regression,
Romano et al. 2019) from lower / upper quantile predictions. ``by=`` gives Mondrian (group-conditional) conformal
prediction: a threshold per group, so coverage holds within every group (classes, sites, subgroups).

Beyond coverage: :func:`conformal_risk_control` picks a threshold so that the expected value of any bounded
loss that shrinks as the threshold grows stays at or below α (Angelopoulos et al., ICLR 2024);
:func:`conformal_multilabel` uses it for multi-label prediction sets that miss at most a fraction α of the true
labels on average; and :func:`adaptive_conformal` gives intervals for time series, where exchangeability fails,
by adapting the miscoverage level online so long-run coverage approaches 1 − α (adaptive conformal inference,
Gibbs & Candès 2021).

With labelled test data, the result reports empirical coverage with a Wilson interval, the coverage per group and
per set size, and set sizes / interval widths — the checks reviewers ask for.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .core.exceptions import InputValidationError
from .core.options import as_float, as_int
from .core.validation import numeric

__all__ = [
    "ConformalSets",
    "ConformalIntervals",
    "conformal_classification",
    "conformal_regression",
    "conformal_quantile",
    "RiskControl",
    "conformal_risk_control",
    "conformal_multilabel",
    "adaptive_conformal",
]


def conformal_quantile(scores: Any, alpha: float) -> float:
    """The split-conformal threshold: the ⌈(n + 1)(1 − α)⌉-th smallest score (infinity when that exceeds n, i.e.
    the calibration set is too small for this α)."""
    alpha = as_float(alpha, "alpha", finite=False)
    s = numeric(scores, "scores").ravel()
    if s.size == 0 or not np.all(np.isfinite(s)):
        raise InputValidationError("Calibration scores must be finite and non-empty.")
    if not 0 < alpha < 1:
        raise InputValidationError(f"alpha must be in (0, 1); got {alpha}.")
    k = math.ceil((s.size + 1) * (1 - alpha))
    if k > s.size:
        return math.inf
    return float(np.partition(s, k - 1)[k - 1])


def _groups(by: Any, n: int, what: str) -> np.ndarray:
    g = np.asarray(by)
    if g.ndim != 1 or g.size != n:
        raise InputValidationError(f"{what} must have one group per example ({n}); got {g.size}.")
    return g


def _cov_text(c: Mapping[str, Any], d: int) -> str:
    return f"{c['coverage']:.{d}f} ({c['low']:.{d}f}–{c['high']:.{d}f}), n={c['n']}"


def _coverage_block(hit: np.ndarray, level: float) -> dict[str, Any]:
    from .stats.intervals import proportion_ci

    k, n = int(hit.sum()), int(hit.size)
    ci = proportion_ci(k, n, level=level)
    return {"coverage": k / n, "low": ci.low, "high": ci.high, "n": n}


# ---------------------------------------------------------------------------------------------- classification


def _class_scores(p: np.ndarray, method: str, lam: float, k_reg: int) -> np.ndarray:
    """Non-conformity score of every class for every row (n × k): the set at threshold q is {j : score ≤ q}."""
    if method == "lac":
        return 1.0 - p
    order = np.argsort(-p, axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    if method == "raps":
        ranks = np.arange(1, p.shape[1] + 1)
        cum = cum + lam * np.maximum(0, ranks - k_reg)[None, :]
    out = np.empty_like(p)
    np.put_along_axis(out, order, cum, axis=1)
    return out


@dataclass(frozen=True)
class ConformalSets:
    """Conformal prediction sets for classification."""

    sets: np.ndarray = field(repr=False)  # n_test × k booleans
    classes: tuple[Any, ...]
    threshold: Any
    alpha: float
    method: str
    n_calibration: int
    coverage: Optional[dict[str, Any]] = None
    by_group: Optional[dict[str, dict[str, Any]]] = None
    by_size: Optional[dict[int, dict[str, Any]]] = None

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    @property
    def sizes(self) -> np.ndarray:
        return np.asarray(self.sets.sum(axis=1))

    @property
    def mean_size(self) -> float:
        return float(self.sizes.mean())

    @property
    def singleton_rate(self) -> float:
        return float(np.mean(self.sizes == 1))

    @property
    def empty_rate(self) -> float:
        return float(np.mean(self.sizes == 0))

    def labels(self, i: int) -> list[Any]:
        """The labels in the prediction set of test example ``i``."""
        return [c for c, keep in zip(self.classes, self.sets[i]) if keep]

    def summary(self, *, digits: int = 3) -> str:
        d = digits
        lines = [
            f"Conformal prediction sets ({self.method}, target coverage {1 - self.alpha:.{d}g}, "
            f"{self.n_calibration} calibration examples)",
            f"  Mean set size {self.mean_size:.{d}f}; singletons {self.singleton_rate:.1%}; empty "
            f"{self.empty_rate:.1%}",
        ]
        if self.coverage:
            c = self.coverage
            lines.append(
                f"  Empirical coverage {c['coverage']:.{d}f} ({c['low']:.{d}f}–{c['high']:.{d}f}), n={c['n']}"
            )
        for title, table in (("group", self.by_group), ("set size", self.by_size)):
            if table:
                lines.append(f"  Coverage by {title}:")
                for k, c in table.items():
                    lines.append(
                        f"    {k!s:<12} {c['coverage']:.{d}f} ({c['low']:.{d}f}–{c['high']:.{d}f}), n={c['n']}"
                    )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {
                "method": self.method,
                "alpha": self.alpha,
                "classes": list(self.classes),
                "threshold": self.threshold,
                "n_calibration": self.n_calibration,
                "mean_size": self.mean_size,
                "singleton_rate": self.singleton_rate,
                "empty_rate": self.empty_rate,
                "coverage": self.coverage,
                "by_group": self.by_group,
                "by_size": self.by_size,
            }
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, digits: int = 3) -> str:
        d = digits
        rows = ["| Quantity | Value |", "| --- | ---: |"]
        rows += [
            f"| Target coverage | {1 - self.alpha:.{d}g} |",
            f"| Mean set size | {self.mean_size:.{d}f} |",
            f"| Singleton sets | {self.singleton_rate:.1%} |",
            f"| Empty sets | {self.empty_rate:.1%} |",
        ]
        if self.coverage:
            c = self.coverage
            rows.append(f"| Empirical coverage | {c['coverage']:.{d}f} ({c['low']:.{d}f}–{c['high']:.{d}f}) |")
        return "\n".join(rows) + "\n"

    def to_html(self, *, digits: int = 3) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))


def _probs(p: Any, what: str) -> np.ndarray:
    a = numeric(p, what)
    if a.ndim != 2 or a.shape[1] < 2:
        raise InputValidationError(f"{what} must be an n × classes probability matrix.")
    if not np.all(np.isfinite(a)) or np.any(a < 0) or np.any(a > 1 + 1e-9):
        raise InputValidationError(f"{what} must hold probabilities in [0, 1].")
    return a


def _label_index(y: Any, classes: Optional[Any], k: int, what: str) -> tuple[np.ndarray, tuple[Any, ...]]:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise InputValidationError(f"{what} must be 1-D: one class label per example.")
    if classes is not None:
        order = list(np.asarray(classes).tolist())
    elif arr.dtype.kind in "iu":
        order = list(range(k))
    else:
        order = sorted(set(arr.tolist()))
    if len(order) != k:
        raise InputValidationError(f"{len(order)} classes for {k} probability columns; pass classes=.")
    pos = {c: i for i, c in enumerate(order)}
    try:
        idx = np.array([pos[v] for v in arr.tolist()], dtype=np.int64)
    except KeyError as exc:
        raise InputValidationError(
            f"{what} has a label that is not a probability column: {exc.args[0]!r}."
        ) from None
    return idx, tuple(order)


def conformal_classification(
    y_cal: Any,
    p_cal: Any,
    p_test: Any,
    *,
    alpha: float = 0.1,
    method: str = "aps",
    y_test: Any = None,
    classes: Any = None,
    by: Any = None,
    by_test: Any = None,
    lam: float = 0.01,
    k_reg: int = 1,
    level: float = 0.95,
) -> ConformalSets:
    """Split-conformal prediction sets from class probabilities (see the module docstring).

    ``y_cal`` / ``p_cal`` are held-out calibration labels and probabilities (n × k); ``p_test`` the probabilities
    to build sets for. ``by`` / ``by_test`` (or ``by="class"``) give group-conditional thresholds. With ``y_test``
    the result also reports coverage overall, per group and per set size."""
    alpha = as_float(alpha, "alpha", finite=False)
    lam = as_float(lam, "lam", finite=False)
    level = as_float(level, "level", finite=False)
    if method not in ("lac", "aps", "raps"):
        raise InputValidationError("method must be 'lac', 'aps' or 'raps'.")
    pc, pt = _probs(p_cal, "p_cal"), _probs(p_test, "p_test")
    if pc.shape[1] != pt.shape[1]:
        raise InputValidationError("p_cal and p_test must have the same number of classes.")
    k = pc.shape[1]
    yc, order = _label_index(y_cal, classes, k, "y_cal")
    if yc.size != pc.shape[0]:
        raise InputValidationError(f"y_cal has {yc.size} labels for {pc.shape[0]} probability rows.")
    cal_scores = _class_scores(pc, method, lam, k_reg)[np.arange(yc.size), yc]
    test_scores = _class_scores(pt, method, lam, k_reg)
    class_conditional = isinstance(by, str) and by == "class"
    if class_conditional:
        thresholds = {}
        sets = np.zeros_like(test_scores, dtype=bool)
        for j in range(k):
            sc = cal_scores[yc == j]
            q = conformal_quantile(sc, alpha) if sc.size else math.inf
            thresholds[order[j]] = q
            sets[:, j] = test_scores[:, j] <= q
        threshold: Any = thresholds
    elif by is not None:
        gc = _groups(by, yc.size, "by")
        if by_test is None:
            raise InputValidationError("Group-conditional conformal prediction needs by_test for the test rows.")
        gt = _groups(by_test, pt.shape[0], "by_test")
        thresholds = {}
        sets = np.zeros_like(test_scores, dtype=bool)
        for g in np.unique(np.concatenate([gc, gt])):
            sc = cal_scores[gc == g]
            q = conformal_quantile(sc, alpha) if sc.size else math.inf
            thresholds[g.item() if hasattr(g, "item") else g] = q
            rows = gt == g
            sets[rows] = test_scores[rows] <= q
        threshold = thresholds
    else:
        threshold = conformal_quantile(cal_scores, alpha)
        sets = test_scores <= threshold
    if method in ("aps", "raps"):
        # the top class is always included (as in the deterministic APS of Romano et al.), so no set is empty
        top = np.argmax(pt, axis=1)
        sets[np.arange(pt.shape[0]), top] = True
    coverage = by_group = by_size = None
    if y_test is not None:
        yt, _ = _label_index(y_test, list(order), k, "y_test")
        if yt.size != pt.shape[0]:
            raise InputValidationError(f"y_test has {yt.size} labels for {pt.shape[0]} probability rows.")
        hit = sets[np.arange(yt.size), yt]
        coverage = _coverage_block(hit, level)
        groups = (
            np.array([order[i] for i in yt], dtype=object)
            if class_conditional or by is None
            else _groups(by_test, yt.size, "by_test")
        )
        by_group = {
            str(g): _coverage_block(hit[groups == g], level) for g in sorted(set(groups.tolist()), key=str)
        }
        sizes = sets.sum(axis=1)
        by_size = {int(s): _coverage_block(hit[sizes == s], level) for s in np.unique(sizes)}
    return ConformalSets(
        sets=sets,
        classes=order,
        threshold=threshold,
        alpha=alpha,
        method=method,
        n_calibration=int(yc.size),
        coverage=coverage,
        by_group=by_group,
        by_size=by_size,
    )


# -------------------------------------------------------------------------------------------------- regression


@dataclass(frozen=True)
class ConformalIntervals:
    """Conformal prediction intervals for regression."""

    lower: np.ndarray = field(repr=False)
    upper: np.ndarray = field(repr=False)
    threshold: Any
    alpha: float
    method: str
    n_calibration: int
    coverage: Optional[dict[str, Any]] = None
    by_group: Optional[dict[str, dict[str, Any]]] = None

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())

    @property
    def widths(self) -> np.ndarray:
        return np.asarray(self.upper - self.lower)

    @property
    def mean_width(self) -> float:
        return float(np.mean(self.widths))

    def summary(self, *, digits: int = 3) -> str:
        d = digits
        lines = [
            f"Conformal prediction intervals ({self.method}, target coverage {1 - self.alpha:.{d}g}, "
            f"{self.n_calibration} calibration examples)",
            f"  Mean width {self.mean_width:.{d}f}; median width {float(np.median(self.widths)):.{d}f}",
        ]
        if self.coverage:
            c = self.coverage
            lines.append(
                f"  Empirical coverage {c['coverage']:.{d}f} ({c['low']:.{d}f}–{c['high']:.{d}f}), n={c['n']}"
            )
        if self.by_group:
            lines.append("  Coverage by group:")
            for k, c in self.by_group.items():
                lines.append(f"    {k:<12} {_cov_text(c, d)}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        from .core.result import _json_safe

        out: dict[str, Any] = _json_safe(
            {
                "method": self.method,
                "alpha": self.alpha,
                "threshold": self.threshold,
                "n_calibration": self.n_calibration,
                "mean_width": self.mean_width,
                "coverage": self.coverage,
                "by_group": self.by_group,
            }
        )
        return out

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self, *, digits: int = 3) -> str:
        d = digits
        rows = ["| Quantity | Value |", "| --- | ---: |"]
        rows += [f"| Target coverage | {1 - self.alpha:.{d}g} |", f"| Mean width | {self.mean_width:.{d}f} |"]
        if self.coverage:
            c = self.coverage
            rows.append(f"| Empirical coverage | {c['coverage']:.{d}f} ({c['low']:.{d}f}–{c['high']:.{d}f}) |")
        return "\n".join(rows) + "\n"

    def to_html(self, *, digits: int = 3) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(digits=digits))


def _vec(x: Any, what: str) -> np.ndarray:
    a = numeric(x, what).ravel()
    if not np.all(np.isfinite(a)):
        raise InputValidationError(f"{what} must be finite.")
    return a


def conformal_regression(
    y_cal: Any,
    pred_cal: Any,
    pred_test: Any,
    *,
    alpha: float = 0.1,
    method: str = "absolute",
    scale_cal: Any = None,
    scale_test: Any = None,
    y_test: Any = None,
    by: Any = None,
    by_test: Any = None,
    level: float = 0.95,
) -> ConformalIntervals:
    """Split-conformal prediction intervals (see the module docstring).

    ``"absolute"``: ``pred_*`` are point predictions; interval pred ± q̂. ``"normalized"``: also give
    ``scale_cal`` / ``scale_test`` (positive per-example scales such as predicted SDs); interval pred ± q̂·scale.
    ``"cqr"``: ``pred_*`` are n × 2 arrays of lower and upper quantile predictions (e.g. the α/2 and 1 − α/2
    quantiles); interval [lo − q̂, hi + q̂]. ``by`` / ``by_test`` give a threshold per group."""
    alpha = as_float(alpha, "alpha", finite=False)
    level = as_float(level, "level", finite=False)
    if method not in ("absolute", "normalized", "cqr"):
        raise InputValidationError("method must be 'absolute', 'normalized' or 'cqr'.")
    yc = _vec(y_cal, "y_cal")
    if method == "cqr":
        pc, pt = numeric(pred_cal, "pred_cal"), numeric(pred_test, "pred_test")
        if pc.ndim != 2 or pc.shape[1] != 2 or pt.ndim != 2 or pt.shape[1] != 2:
            raise InputValidationError("For cqr, pred_cal and pred_test must be n × 2 (lower, upper) quantiles.")
        if not (np.all(np.isfinite(pc)) and np.all(np.isfinite(pt))):
            raise InputValidationError("Quantile predictions must be finite.")
        if pc.shape[0] != yc.size:
            raise InputValidationError(f"pred_cal has {pc.shape[0]} rows for {yc.size} labels.")
        cal_scores = np.maximum(pc[:, 0] - yc, yc - pc[:, 1])
        n_test = pt.shape[0]
    else:
        pc, pt = _vec(pred_cal, "pred_cal"), _vec(pred_test, "pred_test")
        if pc.size != yc.size:
            raise InputValidationError(f"pred_cal has {pc.size} values for {yc.size} labels.")
        cal_scores = np.abs(yc - pc)
        n_test = pt.size
        if method == "normalized":
            if scale_cal is None or scale_test is None:
                raise InputValidationError("method='normalized' needs scale_cal and scale_test.")
            sc, st = _vec(scale_cal, "scale_cal"), _vec(scale_test, "scale_test")
            if sc.size != yc.size or st.size != n_test or np.any(sc <= 0) or np.any(st <= 0):
                raise InputValidationError("scale_cal / scale_test must be positive, one per example.")
            cal_scores = cal_scores / sc

    def bounds(q: float, rows: Any = slice(None)) -> tuple[np.ndarray, np.ndarray]:
        if method == "cqr":
            return pt[rows, 0] - q, pt[rows, 1] + q
        half = q * (_vec(scale_test, "scale_test")[rows] if method == "normalized" else 1.0)
        return pt[rows] - half, pt[rows] + half

    lower = np.empty(n_test)
    upper = np.empty(n_test)
    if by is not None:
        gc = _groups(by, yc.size, "by")
        if by_test is None:
            raise InputValidationError("Group-conditional conformal prediction needs by_test for the test rows.")
        gt = _groups(by_test, n_test, "by_test")
        threshold: Any = {}
        for g in np.unique(np.concatenate([gc, gt])):
            sc_g = cal_scores[gc == g]
            q = conformal_quantile(sc_g, alpha) if sc_g.size else math.inf
            threshold[g.item() if hasattr(g, "item") else g] = q
            rows = gt == g
            lower[rows], upper[rows] = bounds(q, rows)
    else:
        threshold = conformal_quantile(cal_scores, alpha)
        lower, upper = bounds(threshold)
    coverage = by_group = None
    if y_test is not None:
        yt = _vec(y_test, "y_test")
        if yt.size != n_test:
            raise InputValidationError(f"y_test has {yt.size} values for {n_test} predictions.")
        hit = (yt >= lower) & (yt <= upper)
        coverage = _coverage_block(hit, level)
        if by_test is not None:
            gt2 = _groups(by_test, n_test, "by_test")
            by_group = {str(g): _coverage_block(hit[gt2 == g], level) for g in sorted(set(gt2.tolist()), key=str)}
    return ConformalIntervals(
        lower=np.asarray(lower),
        upper=np.asarray(upper),
        threshold=threshold,
        alpha=alpha,
        method=method,
        n_calibration=int(yc.size),
        coverage=coverage,
        by_group=by_group,
    )


# ---------------------------------------------------------------------------------------------- risk control


@dataclass(frozen=True)
class RiskControl:
    """A threshold chosen by conformal risk control: ``lambda_hat`` keeps the expected loss at or below
    ``alpha``."""

    lambda_hat: float
    alpha: float
    bound: float
    n_calibration: int
    calibration_risk: float
    test_risk: Optional[float] = None
    loss: str = "loss"

    def summary(self, *, digits: int = 4) -> str:
        line = (
            f"Conformal risk control ({self.loss}): lambda = {self.lambda_hat:.{digits}g} keeps expected loss ≤ "
            f"{self.alpha:g}; calibration risk {self.calibration_risk:.{digits}g} (n={self.n_calibration})"
        )
        if self.test_risk is not None:
            line += f"; test risk {self.test_risk:.{digits}g}"
        return line

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "lambda_hat": self.lambda_hat,
            "alpha": self.alpha,
            "bound": self.bound,
            "n_calibration": self.n_calibration,
            "calibration_risk": self.calibration_risk,
            "test_risk": self.test_risk,
            "loss": self.loss,
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        rows = "\n".join(f"| {k} | {v} |" for k, v in self.to_dict().items())
        return f"| quantity | value |\n|---|---|\n{rows}"

    def to_html(self) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown())

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())


def conformal_risk_control(
    losses: Any,
    lambdas: Any,
    *,
    alpha: float = 0.1,
    bound: float = 1.0,
    losses_test: Any = None,
    loss: str = "loss",
) -> RiskControl:
    """Conformal risk control. ``losses[i, j]``: the loss of calibration example ``i`` at threshold
    ``lambdas[j]``, in ``[0, bound]`` and non-increasing in λ (larger λ = more conservative). Returns the
    smallest λ with (n / (n + 1)) · mean loss + bound / (n + 1) ≤ α, which guarantees E[loss] ≤ α for a new
    exchangeable example. ``losses_test`` (same layout) reports the realised test risk at that λ."""
    alpha = as_float(alpha, "alpha", finite=False)
    bound = as_float(bound, "bound", finite=False)
    L = numeric(losses, "losses")
    lam = numeric(lambdas, "lambdas").ravel()
    if L.ndim != 2 or L.shape[1] != lam.size or L.shape[0] == 0:
        raise InputValidationError("losses must be n × len(lambdas).")
    if not 0 < alpha < bound:
        raise InputValidationError(f"alpha must be in (0, bound); got {alpha}.")
    if not np.all(np.isfinite(L)) or L.min() < 0 or L.max() > bound:
        raise InputValidationError(f"losses must be finite and in [0, {bound}].")
    if lam.size > 1 and np.any(np.diff(lam) <= 0):
        raise InputValidationError("lambdas must be strictly increasing.")
    n = L.shape[0]
    risk = L.mean(axis=0)
    adjusted = n / (n + 1) * risk + bound / (n + 1)
    ok = np.flatnonzero(adjusted <= alpha)
    if ok.size == 0:
        raise InputValidationError(
            "No lambda in the grid controls the risk at this alpha; extend the grid or add calibration examples."
        )
    j = int(ok[0])
    test_risk = None
    if losses_test is not None:
        Lt = numeric(losses_test, "losses_test")
        if Lt.ndim != 2 or Lt.shape[1] != lam.size or Lt.shape[0] == 0:
            raise InputValidationError("losses_test must be n_test × len(lambdas), with at least one test row.")
        test_risk = float(Lt[:, j].mean())
    return RiskControl(float(lam[j]), float(alpha), float(bound), n, float(risk[j]), test_risk, loss)


def conformal_multilabel(
    y_cal: Any,
    p_cal: Any,
    p_test: Any,
    *,
    alpha: float = 0.1,
    y_test: Any = None,
    level: float = 0.95,
    grid: int = 1000,
) -> ConformalSets:
    """Multi-label prediction sets {labels with probability ≥ 1 − λ} that miss at most a fraction α of each
    example's true labels on average (false-negative rate controlled by :func:`conformal_risk_control`).
    ``y_cal`` / ``y_test``: n × L 0/1 indicators; ``p_cal`` / ``p_test``: n × L probabilities. With ``y_test``,
    ``coverage`` is the fraction of true test labels inside their sets."""
    alpha = as_float(alpha, "alpha", finite=False)
    level = as_float(level, "level", finite=False)
    Yc = numeric(y_cal, "y_cal")
    Pc, Pt = numeric(p_cal, "p_cal"), numeric(p_test, "p_test")
    if Yc.ndim != 2 or Pc.shape != Yc.shape or Pt.ndim != 2 or Pt.shape[1] != Yc.shape[1]:
        raise InputValidationError("y_cal and p_cal must be n × L, and p_test n_test × L.")
    if Yc.size == 0 or Pt.size == 0:
        raise InputValidationError("Need at least one calibration and one test example with at least one label.")
    if not np.all(np.isin(Yc, (0, 1))):
        raise InputValidationError("y_cal must hold 0/1 label indicators.")
    for name, P in (("p_cal", Pc), ("p_test", Pt)):
        if not np.all(np.isfinite(P)) or P.min() < 0 or P.max() > 1:
            raise InputValidationError(f"{name} must hold probabilities in [0, 1].")
    keep = Yc.sum(axis=1) > 0  # the false-negative rate is undefined without true labels
    if not np.any(keep):
        raise InputValidationError("No calibration example has a true label.")
    Yk, Pk = Yc[keep].astype(bool), Pc[keep]
    lambdas = np.linspace(0.0, 1.0, int(grid) + 1)
    # λ ↦ FNR(λ) per example: the share of true labels whose probability is below 1 − λ
    true_p = np.where(Yk, Pk, np.inf)
    order = np.sort(true_p, axis=1)
    n_true = Yk.sum(axis=1)
    missed = np.stack([np.searchsorted(row, 1.0 - lambdas, side="left") for row in order])
    losses = np.minimum(missed, n_true[:, None]) / n_true[:, None]
    rc = conformal_risk_control(losses, lambdas, alpha=alpha, loss="false-negative rate")
    sets = Pt >= 1.0 - rc.lambda_hat
    coverage = None
    if y_test is not None:
        Yt = numeric(y_test, "y_test")
        if Yt.shape != Pt.shape:
            raise InputValidationError("y_test must be n_test × L like p_test.")
        coverage = _coverage_block(sets[Yt.astype(bool)], level)
    return ConformalSets(
        sets=sets,
        classes=tuple(range(Pt.shape[1])),
        threshold=float(1.0 - rc.lambda_hat),
        alpha=float(alpha),
        method="multilabel (false-negative rate risk control)",
        n_calibration=int(keep.sum()),
        coverage=coverage,
    )


def adaptive_conformal(
    y: Any,
    pred: Any,
    *,
    alpha: float = 0.1,
    gamma: float = 0.005,
    warmup: int = 50,
    window: Optional[int] = None,
    level: float = 0.95,
) -> ConformalIntervals:
    """Adaptive conformal inference for a time series (Gibbs & Candès 2021). For each step t after ``warmup``
    the interval is ``pred[t] ± q``, q being the (1 − α_t) quantile of past absolute residuals (the last
    ``window`` if given); α_t is updated by α_{t+1} = α_t + γ (α − miss_t), so coverage over time approaches
    1 − α even when the series drifts. ``y`` and ``pred`` are in time order; the result covers steps
    ``warmup`` onwards, with ``threshold`` the final α_t."""
    alpha = as_float(alpha, "alpha", finite=False)
    gamma = as_float(gamma, "gamma", finite=False)
    level = as_float(level, "level", finite=False)
    warmup = as_int(warmup, "warmup", minimum=1)
    if window is not None:
        window = as_int(window, "window", minimum=1)
    yv, pv = _vec(y, "y"), _vec(pred, "pred")
    if yv.size != pv.size:
        raise InputValidationError(f"y has {yv.size} values for {pv.size} predictions.")
    if not 0 < alpha < 1 or not gamma > 0:
        raise InputValidationError("alpha must be in (0, 1) and gamma positive.")
    warmup = int(warmup)
    if warmup < 1 or warmup >= yv.size:
        raise InputValidationError(f"warmup must be between 1 and {yv.size - 1}; got {warmup}.")
    if window is not None and int(window) < 1:
        raise InputValidationError("window must be at least 1.")
    resid = np.abs(yv - pv)
    a_t = float(alpha)
    m = yv.size - warmup
    lower, upper, hit = np.empty(m), np.empty(m), np.empty(m, dtype=bool)
    for i, t in enumerate(range(warmup, yv.size)):
        past = resid[max(0, t - int(window)) if window else 0 : t]
        if a_t >= 1:
            q = 0.0
        else:  # the ⌈(n + 1)(1 − α_t)⌉-th smallest past residual; infinite when α_t ≤ 0 or history is short
            k = math.ceil((past.size + 1) * (1 - a_t)) if a_t > 0 else past.size + 1
            q = float(np.partition(past, k - 1)[k - 1]) if k <= past.size else math.inf
        lower[i], upper[i] = pv[t] - q, pv[t] + q
        hit[i] = lower[i] <= yv[t] <= upper[i]
        a_t += gamma * (alpha - (0.0 if hit[i] else 1.0))
    return ConformalIntervals(
        lower=lower,
        upper=upper,
        threshold=a_t,
        alpha=float(alpha),
        method="adaptive (ACI)",
        n_calibration=warmup,
        coverage=_coverage_block(hit, level),
    )
