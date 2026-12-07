"""Evaluate data too large for memory, chunk by chunk.

>>> import evalsuite as es
>>> acc = es.StreamingClassification()                  # or StreamingRegression()
>>> for chunk in pd.read_csv("huge.csv", chunksize=1_000_000):
...     acc.update(chunk["label"], chunk["pred"], y_prob=chunk["risk"])
>>> acc.result()                                        # metrics with intervals, like es.evaluate
>>> es.stream_evaluate(pd.read_csv("huge.csv", chunksize=10**6), y_true="label", y_pred="pred", y_prob="risk")

Only small running totals are kept: the confusion matrix; for probabilities, the count of positives and
negatives at each distinct score (exact ROC AUC, average precision, Brier score and log loss; memory grows with
the number of *distinct* scores, so round scores, e.g. to 4 decimals with ``score_decimals=4``, for billions of
rows); for regression, running sums. Totals from separate workers combine with ``merge``. Results equal those of
:func:`evalsuite.evaluate` on all the data at once (up to floating-point summation order); intervals are the
analytic ones (Wilson for proportions, Hanley–McNeil for ROC AUC, normal for mean errors).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .core.exceptions import InputValidationError
from .core.options import as_float
from .core.validation import numeric

__all__ = ["StreamingClassification", "StreamingRegression", "StreamingResult", "stream_evaluate"]


@dataclass(frozen=True)
class StreamingResult:
    """Metrics from a streaming evaluation: ``metrics`` maps name -> {"value", "low", "high"}."""

    task: str
    n: int
    metrics: Mapping[str, Mapping[str, Optional[float]]]
    level: float

    def __getitem__(self, key: str) -> float:
        v = self.metrics[key]["value"]
        return float("nan") if v is None else float(v)

    def summary(self) -> str:
        lines = [f"Streaming {self.task} evaluation (n={self.n}, {self.level:.0%} intervals)"]
        for k, m in self.metrics.items():
            ci = (
                f"  ({m['low']:.4f}–{m['high']:.4f})"
                if m.get("low") is not None and m.get("high") is not None
                else ""
            )
            lines.append(f"  {k:<20} {m['value']:.4f}{ci}" if m["value"] is not None else f"  {k:<20} —")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "n": self.n,
            "level": self.level,
            "metrics": {k: dict(v) for k, v in self.metrics.items()},
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        rows = ["| Metric | Value | CI |", "| --- | ---: | --- |"]
        for k, m in self.metrics.items():
            v = "—" if m["value"] is None else f"{m['value']:.4f}"
            ci = (
                f"{m['low']:.4f}–{m['high']:.4f}" if m.get("low") is not None and m.get("high") is not None else ""
            )
            rows.append(f"| {k} | {v} | {ci} |")
        return "\n".join(rows) + "\n"

    def to_html(self) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown())

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())


def _z(level: float) -> float:
    from . import _stats as stats

    return float(stats.norm.ppf(0.5 + level / 2))


def _wilson(k: float, n: float, level: float) -> tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    from .stats.intervals import proportion_ci

    ci = proportion_ci(round(k), round(n), level=level)
    return float(ci.low), float(ci.high)


class StreamingClassification:
    """Running totals for classification. ``update(y_true, y_pred=None, y_prob=None)`` per chunk; ``y_prob``
    is the positive-class probability (binary tasks). ``pos_label`` names the positive class (default: the
    larger of two labels)."""

    def __init__(self, *, pos_label: Any = None, score_decimals: Optional[int] = None) -> None:
        self.pos_label = pos_label
        self.score_decimals = score_decimals
        self._cm: dict[tuple[Any, Any], int] = {}
        self._labels: set[Any] = set()
        self._scores: dict[float, list[int]] = {}  # score -> [positives, negatives]
        self._brier = 0.0
        self._logloss = 0.0
        self._n_prob = 0

    @property
    def n(self) -> int:
        return sum(self._cm.values()) if self._cm else self._n_prob

    def update(self, y_true: Any, y_pred: Any = None, *, y_prob: Any = None) -> StreamingClassification:
        y = np.asarray(y_true).ravel()
        if y_pred is None and y_prob is None:
            raise InputValidationError("Give y_pred, y_prob or both.")
        if y_pred is not None:
            pr = np.asarray(y_pred).ravel()
            if pr.shape != y.shape:
                raise InputValidationError(f"y_pred has {pr.size} values for {y.size} labels.")
            uy, iy = np.unique(y, return_inverse=True)
            up, ip = np.unique(pr, return_inverse=True)
            counts = np.bincount(iy.ravel() * up.size + ip.ravel(), minlength=uy.size * up.size)
            ly, lp = uy.tolist(), up.tolist()  # Python scalars: 1 and 1.0 are the same label, as in evaluate
            for code in np.flatnonzero(counts):
                key = (ly[code // up.size], lp[code % up.size])
                self._cm[key] = self._cm.get(key, 0) + int(counts[code])
            self._labels.update(ly)
            self._labels.update(lp)
        if y_prob is not None:
            p = numeric(y_prob, "y_prob")
            if p.ndim == 2 and p.shape[1] == 2:
                p = p[:, 1]
            p = p.ravel()
            if p.shape != y.shape:
                raise InputValidationError(f"y_prob has {p.size} values for {y.size} labels.")
            if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
                raise InputValidationError("y_prob must hold probabilities in [0, 1].")
            pos = self._positive(y)
            if self.score_decimals is not None:
                p = np.round(p, int(self.score_decimals))
            self._brier += float(np.sum((p - pos) ** 2))
            q = np.clip(p, 1e-15, 1 - 1e-15)
            self._logloss += float(-np.sum(pos * np.log(q) + (1 - pos) * np.log(1 - q)))
            self._n_prob += int(p.size)
            u, inv = np.unique(p, return_inverse=True)
            npos = np.bincount(inv, weights=pos, minlength=u.size)
            ntot = np.bincount(inv, minlength=u.size)
            for s, a, t in zip(u.tolist(), npos.tolist(), ntot.tolist()):
                cur = self._scores.setdefault(s, [0, 0])
                cur[0] += int(a)
                cur[1] += int(t - a)
        return self

    def _positive(self, y: np.ndarray) -> np.ndarray:
        """1 for the positive class. Outcomes coded 0 / 1 (or False / True) use 1; other labels need
        ``pos_label``, because a single chunk cannot tell which class is positive."""
        if self.pos_label is not None:
            return np.asarray(y == self.pos_label, dtype=float)
        labels = set(np.unique(y).tolist())
        if not labels <= {0, 1}:
            raise InputValidationError(
                "With probabilities, outcomes must be coded 0 / 1, or set pos_label= to name the positive class."
            )
        return np.asarray(y == 1, dtype=float)

    def merge(self, other: StreamingClassification) -> StreamingClassification:
        """Add another accumulator's totals (e.g. from a parallel worker)."""
        for k, v in other._cm.items():
            self._cm[k] = self._cm.get(k, 0) + v
        self._labels |= other._labels
        for s, (a, b) in other._scores.items():
            cur = self._scores.setdefault(s, [0, 0])
            cur[0] += a
            cur[1] += b
        self._brier += other._brier
        self._logloss += other._logloss
        self._n_prob += other._n_prob
        return self

    def result(self, *, level: float = 0.95) -> StreamingResult:
        if not 0 < level < 1:
            raise InputValidationError(f"level must be strictly between 0 and 1; got {level}.")
        out: dict[str, dict[str, Optional[float]]] = {}
        if self._cm:
            labels = sorted(self._labels, key=lambda v: (str(type(v)), v))
            idx = {lab: i for i, lab in enumerate(labels)}
            k = len(labels)
            cm = np.zeros((k, k))
            for (a, b), c in self._cm.items():
                cm[idx[a], idx[b]] = c
            n = cm.sum()
            correct = float(np.trace(cm))
            lo, hi = _wilson(correct, n, level)
            out["accuracy"] = {"value": correct / n, "low": lo, "high": hi}
            if k == 2:
                pos = idx[self.pos_label] if self.pos_label is not None else 1
                neg = 1 - pos
                tp, fn, fp, tn = cm[pos, pos], cm[pos, neg], cm[neg, pos], cm[neg, neg]
                for name, num, den in (
                    ("sensitivity", tp, tp + fn),
                    ("specificity", tn, tn + fp),
                    ("precision", tp, tp + fp),
                    ("npv", tn, tn + fn),
                ):
                    lo, hi = _wilson(num, den, level)
                    out[name] = {"value": num / den if den else None, "low": lo, "high": hi}
                f1d = 2 * tp + fp + fn
                out["f1"] = {"value": 2 * tp / f1d if f1d else None, "low": None, "high": None}
            col, row = cm.sum(axis=0), cm.sum(axis=1)
            pe = float(np.dot(col, row)) / (n * n)
            out["cohen_kappa"] = {
                "value": (correct / n - pe) / (1 - pe) if pe < 1 else None,
                "low": None,
                "high": None,
            }
            cov = n * n - float(np.dot(col, col))
            cov_t = n * n - float(np.dot(row, row))
            num = correct * n - float(np.dot(col, row))
            out["mcc"] = {
                "value": num / math.sqrt(cov * cov_t) if cov > 0 and cov_t > 0 else 0.0,
                "low": None,
                "high": None,
            }
            if k > 2:
                rec = np.diag(cm) / np.where(row > 0, row, 1)
                out["balanced_accuracy"] = {"value": float(np.mean(rec[row > 0])), "low": None, "high": None}
        if self._scores:
            s = np.array(sorted(self._scores))
            a = np.array([self._scores[x][0] for x in s], dtype=float)
            b = np.array([self._scores[x][1] for x in s], dtype=float)
            npos, nneg = a.sum(), b.sum()
            n = npos + nneg
            if npos > 0 and nneg > 0:
                neg_below = np.cumsum(b) - b
                auc = float(np.sum(a * (neg_below + 0.5 * b)) / (npos * nneg))
                q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
                se = math.sqrt(
                    (auc * (1 - auc) + (npos - 1) * (q1 - auc * auc) + (nneg - 1) * (q2 - auc * auc))
                    / (npos * nneg)
                )
                z = _z(level)
                out["roc_auc"] = {"value": auc, "low": max(0.0, auc - z * se), "high": min(1.0, auc + z * se)}
                tp = np.cumsum(a[::-1])
                fp = np.cumsum(b[::-1])
                prec = tp / (tp + fp)
                rec = tp / npos
                prev = np.concatenate([[0.0], rec[:-1]])
                out["average_precision"] = {"value": float(np.sum((rec - prev) * prec)), "low": None, "high": None}
            out["brier_score"] = {"value": float(self._brier / n), "low": None, "high": None}
            out["log_loss"] = {"value": float(self._logloss / n), "low": None, "high": None}
        if not out:
            raise InputValidationError("Nothing to evaluate yet; call update() with some data.")
        return StreamingResult("classification", int(self.n), out, level)


class StreamingRegression:
    """Running sums for regression: MAE, MSE, RMSE, R², mean error (bias) and the Pearson correlation."""

    def __init__(self) -> None:
        self.n = 0
        self._s = dict.fromkeys(("y", "y2", "p", "p2", "yp", "ae", "ae2", "se", "se2", "e"), 0.0)

    def update(self, y_true: Any, y_pred: Any) -> StreamingRegression:
        y = numeric(y_true, "y_true").ravel()
        p = numeric(y_pred, "y_pred").ravel()
        if y.shape != p.shape:
            raise InputValidationError(f"y_pred has {p.size} values for {y.size} targets.")
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
            raise InputValidationError("y_true and y_pred must be finite.")
        with np.errstate(over="ignore", invalid="ignore"):  # huge values give inf, not warnings
            e = p - y
            ae, se = np.abs(e), e * e
            sq = {"y2": y * y, "p2": p * p, "yp": y * p, "ae2": ae * ae, "se2": se * se}
        s = self._s
        with np.errstate(over="ignore", invalid="ignore"):
            for key, arr in (
                ("y", y),
                ("y2", sq["y2"]),
                ("p", p),
                ("p2", sq["p2"]),
                ("yp", sq["yp"]),
                ("ae", ae),
                ("ae2", sq["ae2"]),
                ("se", se),
                ("se2", sq["se2"]),
                ("e", e),
            ):
                s[key] += float(arr.sum())
        self.n += int(y.size)
        return self

    def merge(self, other: StreamingRegression) -> StreamingRegression:
        for k in self._s:
            self._s[k] += other._s[k]
        self.n += other.n
        return self

    def result(self, *, level: float = 0.95) -> StreamingResult:
        n = self.n
        s = {k: np.float64(v) for k, v in self._s.items()}  # overflow gives inf, not an exception
        if n < 2:
            raise InputValidationError("Need at least two observations.")
        z = _z(level)

        def mean_ci(total: Any, total2: Any) -> dict[str, Optional[float]]:
            m = float(total / n)
            var = float(np.maximum(0.0, (total2 - n * np.float64(m) * m) / (n - 1)))
            h = z * math.sqrt(var / n) if math.isfinite(var) else math.inf
            return {"value": m, "low": m - h, "high": m + h}

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mse = mean_ci(s["se"], s["se2"])
            sst = s["y2"] - s["y"] ** 2 / n
            vy = s["y2"] - s["y"] ** 2 / n
            vp = s["p2"] - s["p"] ** 2 / n
            cov = s["yp"] - s["y"] * s["p"] / n
            out: dict[str, dict[str, Optional[float]]] = {
                "mae": mean_ci(s["ae"], s["ae2"]),
                "mse": mse,
                "rmse": {
                    "value": math.sqrt(mse["value"] or 0.0),
                    "low": math.sqrt(max(0.0, mse["low"] or 0.0)),
                    "high": math.sqrt(max(0.0, mse["high"] or 0.0)),
                },
                "r2": {"value": 1 - s["se"] / sst if sst > 0 else None, "low": None, "high": None},
                "mean_error": mean_ci(s["e"], s["se"]),
                "pearson_r": {
                    "value": cov / math.sqrt(vy * vp) if vy > 0 and vp > 0 else None,
                    "low": None,
                    "high": None,
                },
            }
        return StreamingResult("regression", n, out, level)


def stream_evaluate(
    chunks: Iterable[Any],
    *,
    y_true: str,
    y_pred: Optional[str] = None,
    y_prob: Optional[str] = None,
    task: Optional[str] = None,
    level: float = 0.95,
    **kwargs: Any,
) -> StreamingResult:
    """Evaluate an iterable of DataFrame chunks (e.g. ``pd.read_csv(path, chunksize=...)``) by column name.
    ``task`` is "classification" or "regression" (default: classification when ``y_prob`` is given or the first
    chunk's outcome has at most 20 distinct values)."""
    level = as_float(level, "level", finite=False)
    acc: Any = None
    if chunks is None or not hasattr(chunks, "__iter__"):
        raise InputValidationError("chunks must be an iterable of DataFrame chunks.")
    for chunk in chunks:
        if not isinstance(chunk, Mapping) and not hasattr(chunk, "columns"):
            raise InputValidationError("Each chunk must be a DataFrame or a mapping of columns.")
        for col in (y_true, y_pred, y_prob):
            if col is not None and col not in (chunk.columns if hasattr(chunk, "columns") else chunk):
                raise InputValidationError(f"Column {col!r} is not in the data.")
        yt = np.asarray(chunk[y_true])
        if acc is None:
            t = task or ("classification" if y_prob is not None or np.unique(yt).size <= 20 else "regression")
            if t not in ("classification", "regression"):
                raise InputValidationError("task must be 'classification' or 'regression'.")
            acc = StreamingClassification(**kwargs) if t == "classification" else StreamingRegression()
        if isinstance(acc, StreamingRegression):
            if y_pred is None:
                raise InputValidationError("Regression needs y_pred.")
            acc.update(yt, chunk[y_pred])
        else:
            acc.update(
                yt, None if y_pred is None else chunk[y_pred], y_prob=None if y_prob is None else chunk[y_prob]
            )
    if acc is None:
        raise InputValidationError("No chunks to evaluate.")
    result: StreamingResult = acc.result(level=level)
    return result
