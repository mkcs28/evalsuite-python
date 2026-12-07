"""Time-to-event (survival) evaluation with right-censored data.

* :func:`concordance_index` — Harrell's C (``ipcw=False``) or Uno's IPCW C (``ipcw=True``), with a bootstrap
  interval on request.
* :func:`time_dependent_auc` — cumulative/dynamic ROC AUC at each time point (Uno et al. 2007; Hung & Chiang
  2010), and its mean over time.
* :func:`brier_score_survival` / :func:`integrated_brier_score` — Graf et al. (1999) IPCW Brier score at each
  time point and integrated over a time range.
* :func:`survival_calibration` — calibration of predicted survival at one time point: observed (Kaplan–Meier)
  against predicted survival by risk group, the observed / expected ratio and a calibration error.
* The three metrics above take ``n_resamples=`` for subject-level bootstrap intervals.
* :func:`kaplan_meier` — the Kaplan–Meier estimate (and of the censoring distribution, ``reverse=True``).

Conventions follow scikit-survival, and the results agree with it (tests in ``tests/test_survival.py``):
``event`` is True / 1 for an observed event and False / 0 for censoring; ``risk`` is a risk score (higher means
earlier events); survival-probability ``estimate`` columns correspond to ``times``. Inverse-probability-of-
censoring weights come from the Kaplan–Meier estimate of the censoring distribution fitted on
``train_time`` / ``train_event`` (default: the evaluation data).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .core.exceptions import InputValidationError
from .core.options import MAX_DRAWS, as_float, as_int, make_rng
from .core.result import MetricResult
from .core.validation import numeric

__all__ = [
    "SurvivalCurve",
    "brier_score_survival",
    "concordance_index",
    "integrated_brier_score",
    "kaplan_meier",
    "SurvivalCalibration",
    "survival_calibration",
    "time_dependent_auc",
]


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal rule (np.trapezoid on NumPy 2, written out for NumPy 1.x)."""
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def _survival_inputs(time: Any, event: Any) -> tuple[np.ndarray, np.ndarray]:
    t = numeric(time, "time").ravel()
    e = np.asarray(event).ravel()
    if t.size == 0 or t.shape != e.shape:
        raise InputValidationError(
            f"time and event must be non-empty and the same length; got {t.size} times and {e.size} events."
        )
    if not np.all(np.isfinite(t)):
        raise InputValidationError("time contains NaN or infinite values.")
    if e.dtype != bool:
        if not np.all(np.isin(e, (0, 1))):
            raise InputValidationError("event must be boolean or 0 / 1 (1 = event observed, 0 = censored).")
        e = e.astype(bool)
    return t, e


@dataclass(frozen=True)
class SurvivalCurve:
    """A step function: ``prob[k]`` holds from ``time[k]`` until the next time point."""

    time: np.ndarray
    prob: np.ndarray

    def __call__(self, t: Any) -> np.ndarray:
        idx = np.searchsorted(self.time, np.asarray(t, dtype=float), side="right") - 1
        out = np.where(idx >= 0, self.prob[np.clip(idx, 0, None)], 1.0)
        return np.asarray(out, dtype=float)


def kaplan_meier(time: Any, event: Any, *, reverse: bool = False) -> SurvivalCurve:
    """Kaplan–Meier survival curve; ``reverse=True`` estimates the censoring distribution G(t) (at tied times,
    events leave the risk set before censorings, as in scikit-survival)."""
    t, e = _survival_inputs(time, event)
    uniq, inv = np.unique(t, return_inverse=True)
    n_events = np.bincount(inv, weights=e.astype(float), minlength=uniq.size)
    n_total = np.bincount(inv, minlength=uniq.size).astype(float)
    at_risk = n_total[::-1].cumsum()[::-1]
    if reverse:
        if e.all():
            return SurvivalCurve(uniq, np.ones(uniq.size))
        d = np.asarray(n_total - n_events, dtype=float)  # censorings
        r = np.asarray(at_risk - n_events, dtype=float)
    else:
        d, r = n_events, at_risk
    ratio = np.divide(d, r, out=np.zeros_like(d), where=d != 0)
    return SurvivalCurve(uniq, np.cumprod(1.0 - ratio))


def _censoring(time: np.ndarray, event: np.ndarray, train_time: Any, train_event: Any) -> SurvivalCurve:
    if (train_time is None) != (train_event is None):
        raise InputValidationError("Give both train_time and train_event, or neither.")
    if train_time is None:
        return kaplan_meier(time, event, reverse=True)
    return kaplan_meier(train_time, train_event, reverse=True)


class _Fenwick:
    def __init__(self, n: int) -> None:
        self.n = n
        self.tree = np.zeros(n + 1)

    def add(self, i: int, v: float) -> None:
        i += 1
        while i <= self.n:
            self.tree[i] += v
            i += i & -i

    def prefix(self, i: int) -> float:  # sum of positions [0, i)
        s = 0.0
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return float(s)


def _concordance(t: np.ndarray, e: np.ndarray, r: np.ndarray, w: np.ndarray, tol: float) -> tuple[float, int]:
    """Concordance sums in the compiled core when available (bit-identical), else in Python."""
    from ._native import array_view, core

    if core is not None:
        tt, tv = array_view(np.ascontiguousarray(t, dtype=np.float64), np.float64)
        ee, ev = array_view(np.ascontiguousarray(e, dtype=np.uint8), np.uint8)
        rr, rv = array_view(np.ascontiguousarray(r, dtype=np.float64), np.float64)
        ww, wv = array_view(np.ascontiguousarray(w, dtype=np.float64), np.float64)
        num, den, pairs = core.concordance(tv, ev, rv, wv, float(tol))
        del tt, ee, rr, ww
        if den == 0:
            raise InputValidationError(
                "No comparable pairs: the concordance index needs at least one observed event "
                "before another subject's time."
            )
        return num / den, int(pairs)
    return _concordance_python(t, e, r, w, tol)


def _concordance_python(
    t: np.ndarray, e: np.ndarray, r: np.ndarray, w: np.ndarray, tol: float
) -> tuple[float, int]:
    """Σ_i w_i (concordant_i + ties_i / 2) / Σ_i w_i comparable_i over events i; comparable j: t_j > t_i, or
    t_j == t_i with j censored. O(n log n)."""
    order_r = np.sort(r)
    fen = _Fenwick(r.size)
    # Each subject sits at the first sorted position of its risk value, so a prefix sum up to position p counts
    # the inserted subjects whose risk is below order_r[p].
    slot = np.searchsorted(order_r, r, side="left")
    num = den = 0.0
    pairs = 0
    order_t = np.argsort(-t, kind="stable")
    i = 0
    n = t.size
    inserted = 0
    while i < n:
        j = i
        ti = t[order_t[i]]
        while j < n and t[order_t[j]] == ti:
            j += 1
        group = order_t[i:j]
        cens = group[~e[group]]
        evts = group[e[group]]
        # censored subjects at this time are comparable to events at the same time: insert them first
        for k in cens:
            fen.add(int(slot[k]), 1.0)
            inserted += 1
        for k in evts:
            lo = int(np.searchsorted(order_r, r[k] - tol, side="left"))
            hi = int(np.searchsorted(order_r, r[k] + tol, side="right"))
            less = fen.prefix(lo)
            ties = fen.prefix(hi) - less
            if inserted:
                num += w[k] * (less + 0.5 * ties)
                den += w[k] * inserted
                pairs += inserted
        for k in evts:
            fen.add(int(slot[k]), 1.0)
            inserted += 1
        i = j
    if den == 0:
        raise InputValidationError(
            "No comparable pairs: the concordance index needs at least one observed event "
            "before another subject's time."
        )
    return num / den, pairs


def _bootstrap_concordance(
    t: np.ndarray, e: np.ndarray, r: np.ndarray, tol: float, rng: np.random.Generator, n_resamples: int
) -> Optional[list[float]]:
    """Harrell's C on every bootstrap resample in the compiled core (resamples in parallel, in chunks), with the
    same resample indices as drawing them one by one; None without the core."""
    from ._native import array_view, core

    if core is None:
        return None
    n = t.size
    tt, tv = array_view(t, np.float64)
    ee, ev = array_view(e, np.uint8)
    rr, rv = array_view(r, np.float64)
    ww, wv = array_view(np.ones(n), np.float64)
    vals: list[float] = []
    step = max(1, min(n_resamples, 2_000_000 // max(1, n)))
    done = 0
    while done < n_resamples:
        rows = min(step, n_resamples - done)
        idx = np.stack([rng.integers(0, n, n) for _ in range(rows)])
        ii, iv = array_view(idx, np.int64)
        for num, den, _ in core.concordance_resamples(tv, ev, rv, wv, float(tol), iv, rows):
            if den != 0:
                vals.append(num / den)
        del ii
        done += rows
    del tt, ee, rr, ww
    return vals


def concordance_index(
    time: Any,
    event: Any,
    risk: Any,
    *,
    ipcw: bool = False,
    tau: Optional[float] = None,
    train_time: Any = None,
    train_event: Any = None,
    tied_tol: float = 1e-8,
    ci: Optional[str] = None,
    level: float = 0.95,
    n_resamples: int = 1000,
    random_state: Optional[int] = 0,
) -> MetricResult:
    """Concordance index for risk scores: the share of comparable pairs whose higher-risk member fails first
    (ties in risk count 1/2). ``ipcw=False``: Harrell's C. ``ipcw=True``: Uno's C, pairs weighted by 1 / G(t_i)²
    (censoring KM from ``train_*``), optionally truncated at ``tau``. ``ci="bootstrap"`` adds a percentile
    interval over resampled subjects."""
    if tau is not None:
        tau = as_float(tau, "tau", finite=False)
    tied_tol = as_float(tied_tol, "tied_tol", finite=False)
    level = as_float(level, "level", finite=False)
    n_resamples = as_int(n_resamples, "n_resamples", minimum=1, maximum=MAX_DRAWS)
    t, e = _survival_inputs(time, event)
    r = numeric(risk, "risk").ravel()
    if r.shape != t.shape or not np.all(np.isfinite(r)):
        raise InputValidationError(
            f"risk must be finite and have one value per subject ({t.size}); got {r.size} value(s)"
            + ("." if r.shape != t.shape else " including NaN or infinite values.")
        )

    def weights(tt: np.ndarray, ee: np.ndarray) -> np.ndarray:
        if not ipcw:
            return np.ones(tt.size)
        g = _censoring(tt, ee, train_time, train_event)(tt)
        if np.any(g[ee] == 0):
            raise InputValidationError("The censoring survival function is zero at an event time.")
        w = np.zeros(tt.size)
        w[ee] = 1.0 / g[ee] ** 2
        if tau is not None:
            w[tt >= tau] = 0.0
        return w

    value, pairs = _concordance(t, e, r, weights(t, e), tied_tol)
    params: dict[str, Any] = {"method": "uno" if ipcw else "harrell", "comparable_pairs": pairs}
    if tau is not None:
        params["tau"] = float(tau)
    if ci == "bootstrap":
        rng = make_rng(random_state)
        vals = _bootstrap_concordance(t, e, r, tied_tol, rng, n_resamples) if not ipcw else None
        if vals is None:
            vals = []
            for _ in range(n_resamples):
                idx = rng.integers(0, t.size, t.size)
                try:
                    vals.append(_concordance(t[idx], e[idx], r[idx], weights(t[idx], e[idx]), tied_tol)[0])
                except InputValidationError:
                    continue
        a = (1 - level) / 2
        params.update(
            ci_low=float(np.quantile(vals, a)),
            ci_high=float(np.quantile(vals, 1 - a)),
            ci_level=level,
            ci_method="percentile bootstrap",
        )
    elif ci is not None:
        raise InputValidationError("ci must be None or 'bootstrap'.")
    return MetricResult(name="Concordance index", value=float(value), metric="concordance_index", params=params)


def _times(t: np.ndarray, times: Any) -> np.ndarray:
    ts = np.unique(np.atleast_1d(numeric(times, "times")))
    if ts.size == 0 or ts.max() >= t.max() or ts.min() < t.min():
        raise InputValidationError(
            f"times must lie within the follow-up of the evaluation data: [{t.min():g}, {t.max():g})."
        )
    return ts


def time_dependent_auc(
    time: Any,
    event: Any,
    risk: Any,
    times: Any,
    *,
    train_time: Any = None,
    train_event: Any = None,
    tied_tol: float = 1e-8,
    n_resamples: int = 0,
    level: float = 0.95,
    random_state: Optional[int] = 0,
) -> MetricResult:
    """Cumulative/dynamic AUC at each of ``times``: how well the risk scores separate subjects with an event by
    time t (cases, IPCW-weighted) from those still event-free after t (controls). ``risk`` is one score per subject
    or one column per time point. ``value`` is the mean AUC weighted by the Kaplan–Meier drop over the times;
    ``params["auc"]`` the per-time values. ``n_resamples`` > 0 adds subject-level bootstrap intervals
    (``params["ci_low"]`` / ``["ci_high"]`` for the mean, ``["auc_ci_low"]`` / ``["auc_ci_high"]`` per time)."""
    tied_tol = as_float(tied_tol, "tied_tol", finite=False)
    level = as_float(level, "level", finite=False)
    n_resamples = as_int(n_resamples, "n_resamples", minimum=0, maximum=MAX_DRAWS)
    if n_resamples:
        return _with_bootstrap(
            time_dependent_auc,
            "auc",
            time,
            event,
            risk,
            times,
            n_resamples=n_resamples,
            level=level,
            random_state=random_state,
            train_time=train_time,
            train_event=train_event,
            tied_tol=tied_tol,
        )
    t, e = _survival_inputs(time, event)
    ts = _times(t, times)
    est = numeric(risk, "risk")
    if not np.all(np.isfinite(est)):
        raise InputValidationError("risk must be finite.")
    n, m = t.size, ts.size
    if est.ndim == 1:
        if est.size != n:
            raise InputValidationError("risk must have one value per subject.")
        est = np.broadcast_to(est[:, None], (n, m))
    elif est.shape != (n, m):
        raise InputValidationError(f"risk must be (n_subjects,) or (n_subjects, {m}).")
    g = _censoring(t, e, train_time, train_event)(t)
    ipcw = np.zeros(n)
    if np.any(g[e] == 0):
        raise InputValidationError("The censoring survival function is zero at an event time.")
    ipcw[e] = 1.0 / g[e]
    scores = np.empty(m)
    for k, tk in enumerate(ts):
        o = np.argsort(-est[:, k], kind="quicksort")
        s, tt, ee, w = est[o, k], t[o], e[o], ipcw[o]
        case = (tt <= tk) & ee
        control = tt > tk
        if not case.any() or not control.any():
            raise InputValidationError(f"No cases or no controls at time {tk:g}.")
        tp = np.cumsum(case * w)
        fp = np.cumsum(control).astype(float)
        tp, fp = tp / tp[-1], fp / control.sum()
        tied = np.abs(np.diff(np.r_[np.inf, s])) <= tied_tol
        drop = np.flatnonzero(tied) - 1
        tp, fp = np.delete(tp, drop), np.delete(fp, drop)
        tp, fp = np.r_[0.0, tp], np.r_[0.0, fp]
        scores[k] = float(_trapezoid(tp, fp))
    if m == 1:
        mean = float(scores[0])
    else:
        s_t = kaplan_meier(t, e)(ts)
        d = -np.diff(np.r_[1.0, s_t])
        mean = float((scores * d).sum() / (1.0 - s_t[-1]))
    return MetricResult(
        name="Time-dependent AUC",
        value=mean,
        metric="time_dependent_auc",
        params={"times": ts.tolist(), "auc": scores.tolist(), "method": "cumulative/dynamic, IPCW"},
    )


def _brier(t: np.ndarray, e: np.ndarray, est: np.ndarray, ts: np.ndarray, g: SurvivalCurve) -> np.ndarray:
    g_t = g(ts)
    g_t[g_t == 0] = np.inf
    g_y = g(t)
    g_y[g_y == 0] = np.inf
    out = np.empty(ts.size)
    for k, tk in enumerate(ts):
        s = est[:, k]
        case = (t <= tk) & e
        control = t > tk
        out[k] = float(np.mean(s * s * case / g_y + (1.0 - s) ** 2 * control / g_t[k]))
    return out


def _estimate(est: Any, n: int, m: int) -> np.ndarray:
    a = numeric(est, "estimates")
    if a.ndim == 1 and m == 1:
        a = a.reshape(-1, 1)
    if a.shape != (n, m):
        raise InputValidationError(f"estimate must hold survival probabilities of shape (n_subjects, {m}).")
    if not np.all((a >= 0) & (a <= 1)):
        raise InputValidationError("estimate must hold survival probabilities in [0, 1].")
    return a


def brier_score_survival(
    time: Any,
    event: Any,
    estimate: Any,
    times: Any,
    *,
    train_time: Any = None,
    train_event: Any = None,
    n_resamples: int = 0,
    level: float = 0.95,
    random_state: Optional[int] = 0,
) -> MetricResult:
    """IPCW Brier score (Graf et al. 1999) of predicted survival probabilities ``estimate[:, k]`` = P(T > times[k])
    at each time point; ``value`` is the mean over times, ``params["brier"]`` the per-time values."""
    level = as_float(level, "level", finite=False)
    n_resamples = as_int(n_resamples, "n_resamples", minimum=0, maximum=MAX_DRAWS)
    if n_resamples:
        return _with_bootstrap(
            brier_score_survival,
            "brier",
            time,
            event,
            estimate,
            times,
            n_resamples=n_resamples,
            level=level,
            random_state=random_state,
            train_time=train_time,
            train_event=train_event,
        )
    t, e = _survival_inputs(time, event)
    ts = _times(t, times)
    est = _estimate(estimate, t.size, ts.size)
    b = _brier(t, e, est, ts, _censoring(t, e, train_time, train_event))
    return MetricResult(
        name="Brier score (survival)",
        value=float(b.mean()),
        metric="brier_score_survival",
        params={"times": ts.tolist(), "brier": b.tolist(), "method": "IPCW, Graf et al. (1999)"},
    )


def integrated_brier_score(
    time: Any,
    event: Any,
    estimate: Any,
    times: Any,
    *,
    train_time: Any = None,
    train_event: Any = None,
    n_resamples: int = 0,
    level: float = 0.95,
    random_state: Optional[int] = 0,
) -> MetricResult:
    """Integrated Brier score: the IPCW Brier score integrated over ``times`` (trapezoidal rule) and divided by
    the time range. Needs at least two time points. Lower is better; 0.25 is the score of predicting 0.5."""
    level = as_float(level, "level", finite=False)
    n_resamples = as_int(n_resamples, "n_resamples", minimum=0, maximum=MAX_DRAWS)
    if n_resamples:
        return _with_bootstrap(
            integrated_brier_score,
            "brier",
            time,
            event,
            estimate,
            times,
            n_resamples=n_resamples,
            level=level,
            random_state=random_state,
            train_time=train_time,
            train_event=train_event,
        )
    t, e = _survival_inputs(time, event)
    ts = _times(t, times)
    if ts.size < 2:
        raise InputValidationError("integrated_brier_score needs at least two time points.")
    est = _estimate(estimate, t.size, ts.size)
    b = _brier(t, e, est, ts, _censoring(t, e, train_time, train_event))
    value = float(_trapezoid(b, ts) / (ts[-1] - ts[0]))
    if not math.isfinite(value):
        raise InputValidationError("The integrated Brier score is undefined for these times (censoring weights).")
    return MetricResult(
        name="Integrated Brier score",
        value=value,
        metric="integrated_brier_score",
        params={"times": ts.tolist(), "brier": b.tolist(), "range": [float(ts[0]), float(ts[-1])]},
    )


def _with_bootstrap(
    fn: Any,
    key: str,
    time: Any,
    event: Any,
    pred: Any,
    times: Any,
    *,
    n_resamples: int,
    level: float,
    random_state: Optional[int],
    **kwargs: Any,
) -> MetricResult:
    """``fn`` on the data plus percentile intervals from resampling subjects (the censoring distribution is
    re-estimated in every resample unless training data are given). Resamples with no cases or controls at some
    time are skipped and counted in ``params["n_failed"]``."""
    if int(n_resamples) < 100:
        raise InputValidationError(f"n_resamples must be 0 (no intervals) or at least 100; got {n_resamples}.")
    if not 0 < level < 1:
        raise InputValidationError(f"level must be strictly between 0 and 1; got {level}.")
    base = fn(time, event, pred, times, **kwargs)
    t, e = _survival_inputs(time, event)
    pr = np.asarray(pred, dtype=float)
    ts = np.asarray(base.params["times"], dtype=float)
    rng = make_rng(random_state)
    vals, per = [], []
    failed = 0
    for _ in range(int(n_resamples)):
        idx = rng.integers(0, t.size, t.size)
        try:
            r = fn(t[idx], e[idx], pr[idx], ts, **kwargs)
        except InputValidationError:
            failed += 1
            continue
        if math.isfinite(r.value):
            vals.append(r.value)
            per.append(r.params[key])
        else:
            failed += 1
    if len(vals) < 0.5 * n_resamples:
        raise InputValidationError("Too many bootstrap resamples failed; use fewer or earlier time points.")
    a = (1 - level) / 2
    arr = np.asarray(per, dtype=float)
    params = dict(base.params)
    params.update(
        {
            "ci_low": float(np.quantile(vals, a)),
            "ci_high": float(np.quantile(vals, 1 - a)),
            f"{key}_ci_low": np.quantile(arr, a, axis=0).tolist(),
            f"{key}_ci_high": np.quantile(arr, 1 - a, axis=0).tolist(),
            "level": level,
            "n_resamples": int(n_resamples),
            "n_failed": failed,
            "ci_method": "bootstrap-percentile (subjects resampled)",
        }
    )
    return MetricResult(name=base.name, value=base.value, metric=base.metric, params=params)


@dataclass(frozen=True)
class SurvivalCalibration:
    """Calibration of predicted survival at ``time``. ``groups``: per risk group the number of subjects, the
    mean predicted survival, the Kaplan–Meier observed survival with its Greenwood interval. ``oe_ratio``:
    observed / expected events (1 = calibrated in the large); ``ici``: mean absolute difference between
    predicted and observed survival across groups, weighted by group size."""

    time: float
    groups: tuple[dict[str, float], ...]
    observed: float
    expected: float
    oe_ratio: float
    oe_ci: tuple[float, float]
    ici: float
    level: float

    def summary(self) -> str:
        lines = [
            f"Survival calibration at t = {self.time:g}: observed survival {self.observed:.3f}, mean predicted "
            f"{self.expected:.3f}; O/E events {self.oe_ratio:.3f} ({self.oe_ci[0]:.3f}–{self.oe_ci[1]:.3f}); "
            f"ICI {self.ici:.4f}",
            "  group      n   predicted   observed (interval)",
        ]
        for i, g in enumerate(self.groups, 1):
            lines.append(
                f"  {i:>5} {g['n']:>6.0f}   {g['predicted']:.3f}       {g['observed']:.3f} "
                f"({g['low']:.3f}–{g['high']:.3f})"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time,
            "groups": [dict(g) for g in self.groups],
            "observed": self.observed,
            "expected": self.expected,
            "oe_ratio": self.oe_ratio,
            "oe_ci": list(self.oe_ci),
            "ici": self.ici,
            "level": self.level,
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        import json

        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        head = "| group | n | predicted | observed | low | high |\n|---|---|---|---|---|---|"
        body = "\n".join(
            f"| {i} | {g['n']:.0f} | {g['predicted']:.4f} | {g['observed']:.4f} | {g['low']:.4f} | "
            f"{g['high']:.4f} |"
            for i, g in enumerate(self.groups, 1)
        )
        return (
            f"Calibration at t = {self.time:g}: O/E {self.oe_ratio:.3f} "
            f"({self.oe_ci[0]:.3f}–{self.oe_ci[1]:.3f}), ICI {self.ici:.4f}\n\n{head}\n{body}"
        )

    def to_html(self) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown())

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())


def _km_at(t: np.ndarray, e: np.ndarray, at: float) -> tuple[float, float]:
    """Kaplan–Meier survival at ``at`` and its Greenwood variance."""
    order = np.argsort(t, kind="mergesort")
    tt, ee = t[order], e[order]
    uniq = np.unique(tt[ee & (tt <= at)])
    s, var_sum = 1.0, 0.0
    for u in uniq:
        n_risk = float(np.sum(tt >= u))
        d = float(np.sum((tt == u) & ee))
        s *= 1.0 - d / n_risk
        if n_risk > d:
            var_sum += d / (n_risk * (n_risk - d))
    return s, s * s * var_sum


def survival_calibration(
    time: Any, event: Any, survival: Any, at: float, *, n_groups: int = 10, level: float = 0.95
) -> SurvivalCalibration:
    """Calibration of predicted survival probabilities ``survival`` = P(T > at) (one per subject): subjects are
    split into ``n_groups`` equal-size groups by predicted survival, and each group's mean prediction is compared
    with its Kaplan–Meier survival at ``at`` (Greenwood interval, log–log scale). The observed / expected event
    ratio uses the overall Kaplan–Meier event probability against the mean predicted event probability, with a
    Poisson-type interval (Riley et al. 2024)."""
    at = as_float(at, "at", finite=False)
    level = as_float(level, "level", finite=False)
    t, e = _survival_inputs(time, event)
    sv = numeric(survival, "survival").ravel()
    if sv.size != t.size:
        raise InputValidationError(f"survival has {sv.size} values for {t.size} subjects.")
    if not np.all((sv >= 0) & (sv <= 1)):
        raise InputValidationError("survival must hold probabilities in [0, 1].")
    at = float(at)
    if not (math.isfinite(at) and at > 0):
        raise InputValidationError(f"at must be a positive time; got {at}.")
    if int(n_groups) < 2 or t.size < 2 * int(n_groups):
        raise InputValidationError("Need n_groups >= 2 and at least two subjects per group.")
    if not 0 < level < 1:
        raise InputValidationError(f"level must be strictly between 0 and 1; got {level}.")
    from . import _stats as _st

    z = float(_st.norm.ppf(0.5 + level / 2))
    order = np.argsort(sv, kind="mergesort")
    groups = []
    ici_num = 0.0
    for chunk in np.array_split(order, int(n_groups)):
        s_obs, var = _km_at(t[chunk], e[chunk], at)
        if 0 < s_obs < 1 and var > 0:
            se = math.sqrt(var) / (s_obs * abs(math.log(s_obs)))
            lo, hi = s_obs ** math.exp(z * se), s_obs ** math.exp(-z * se)
        else:
            lo = hi = s_obs
        pred = float(sv[chunk].mean())
        groups.append({"n": float(chunk.size), "predicted": pred, "observed": s_obs, "low": lo, "high": hi})
        ici_num += chunk.size * abs(pred - s_obs)
    observed, _ = _km_at(t, e, at)
    expected = float(sv.mean())
    obs_events, exp_events = 1.0 - observed, 1.0 - expected
    if exp_events <= 0:
        raise InputValidationError("Predicted survival is 1 for everyone; no events are expected.")
    oe = obs_events / exp_events
    n_events = float(np.sum(e & (t <= at)))
    if oe > 0 and n_events > 0:
        half = z / math.sqrt(n_events)
        oe_ci = (oe * math.exp(-half), oe * math.exp(half))
    else:
        oe_ci = (oe, oe)
    return SurvivalCalibration(
        time=at,
        groups=tuple(groups),
        observed=observed,
        expected=expected,
        oe_ratio=oe,
        oe_ci=oe_ci,
        ici=ici_num / t.size,
        level=level,
    )
