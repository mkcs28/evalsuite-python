"""Decision-threshold tuning for binary scores: the threshold that best meets an objective (F1, Youden's J,
accuracy, lowest cost, or the best precision / recall under a floor on the other), with a bootstrap interval for
the threshold.

Module notes and examples: docs/modules.md#evalsuiteclassificationthreshold.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np

from ..core.exceptions import InputValidationError, MetricInputError
from ..core.export import ReportMixin
from ..core.options import as_float, as_int, make_rng
from ..core.types import ArrayLike, FloatArray
from .scoring import _curve, binary_scores

__all__ = ["ThresholdResult", "tune_threshold"]

Objective = Literal["f1", "youden", "accuracy", "cost", "precision", "recall"]


@dataclass(frozen=True, repr=False)
class ThresholdResult(ReportMixin):
    """The chosen threshold (predict positive when ``score >= threshold``), the objective's value there, the
    operating point it gives, and a bootstrap interval for the threshold when requested."""

    threshold: float
    objective: str
    value: float
    precision: float
    recall: float
    specificity: float
    low: Optional[float] = None
    high: Optional[float] = None
    params: dict[str, Any] = field(default_factory=dict)

    def summary(self, *, digits: int = 3) -> str:
        ci = f" [{self.low:.{digits}g}, {self.high:.{digits}g}]" if self.low is not None else ""
        return (
            f"Threshold {self.threshold:.{digits}g}{ci} ({self.objective} = {self.value:.{digits}f}): "
            f"precision {self.precision:.{digits}f}, recall {self.recall:.{digits}f}, "
            f"specificity {self.specificity:.{digits}f}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "objective": self.objective,
            "value": self.value,
            "precision": self.precision,
            "recall": self.recall,
            "specificity": self.specificity,
            "low": self.low,
            "high": self.high,
            "params": dict(self.params),
        }

    def to_html(self) -> str:
        return f"<p>{html.escape(self.summary())}</p>"


def _scores(
    fps: FloatArray, tps: FloatArray, objective: str, floor: Optional[float], c_fp: float, c_fn: float
) -> tuple[FloatArray, FloatArray]:
    """Objective at each candidate threshold (higher is better) and a mask of admissible thresholds."""
    p_all, n_all = tps[-1], fps[-1]
    rec = tps / p_all
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tps + fps > 0, tps / (tps + fps), 1.0)
    ok = np.ones(tps.shape, dtype=bool)
    if objective == "f1":
        val = np.where(prec + rec > 0, 2 * prec * rec / np.where(prec + rec > 0, prec + rec, 1.0), 0.0)
    elif objective == "youden":
        val = rec - fps / n_all
    elif objective == "accuracy":
        val = (tps + (n_all - fps)) / (p_all + n_all)
    elif objective == "cost":
        val = -(c_fp * fps + c_fn * (p_all - tps))
    elif objective == "precision":
        val, ok = prec, rec >= (floor if floor is not None else 0.0)
    else:  # recall
        val, ok = rec, prec >= (floor if floor is not None else 0.0)
    return val, ok


def _best(
    y: FloatArray, s: FloatArray, w: FloatArray, objective: str, floor: Any, c_fp: float, c_fn: float
) -> Any:
    fps, tps, thr = _curve(y, s, w)
    if tps[-1] == 0 or fps[-1] == 0:
        raise MetricInputError("Threshold tuning needs positive and negative examples.")
    val, ok = _scores(fps, tps, objective, floor, c_fp, c_fn)
    if not ok.any():
        raise MetricInputError(
            f"No threshold reaches the required {'recall' if objective == 'precision' else 'precision'}."
        )
    cand = np.flatnonzero(ok)
    i = int(cand[np.argmax(val[cand])])  # ties: the highest threshold (fewest positives)
    return i, fps, tps, thr, val


def tune_threshold(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    objective: Objective = "f1",
    min_recall: Optional[float] = None,
    min_precision: Optional[float] = None,
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    n_resamples: int = 0,
    level: float = 0.95,
    random_state: Any = None,
) -> ThresholdResult:
    """The decision threshold (predict positive when ``score >= threshold``) that maximises ``objective``:

    - ``"f1"``, ``"youden"`` (TPR − FPR) or ``"accuracy"``;
    - ``"cost"``: the lowest ``cost_fp × FP + cost_fn × FN``;
    - ``"precision"`` with ``min_recall=...``: the best precision with at least that recall;
    - ``"recall"`` with ``min_precision=...``: the best recall with at least that precision.

    Candidate thresholds are the distinct scores; ties go to the highest threshold. With ``n_resamples > 0`` the
    threshold is re-tuned on that many bootstrap resamples and a percentile interval is reported, showing how
    stable the choice is. Choose the threshold on validation data, not on the test set you report."""
    if objective not in ("f1", "youden", "accuracy", "cost", "precision", "recall"):
        raise InputValidationError(
            f"objective must be 'f1', 'youden', 'accuracy', 'cost', 'precision' or 'recall'; got {objective!r}."
        )
    floor: Optional[float] = None
    if objective == "precision":
        if min_recall is None:
            raise InputValidationError("objective='precision' needs min_recall.")
        floor = as_float(min_recall, "min_recall")
    if objective == "recall":
        if min_precision is None:
            raise InputValidationError("objective='recall' needs min_precision.")
        floor = as_float(min_precision, "min_precision")
    if floor is not None and not 0 <= floor <= 1:
        raise InputValidationError(f"The floor must be in [0, 1]; got {floor}.")
    c_fp, c_fn = as_float(cost_fp, "cost_fp"), as_float(cost_fn, "cost_fn")
    if c_fp < 0 or c_fn < 0:
        raise InputValidationError("cost_fp and cost_fn must be non-negative.")
    reps = as_int(n_resamples, "n_resamples", minimum=0)
    lv = as_float(level, "level")
    if not 0 < lv < 1:
        raise InputValidationError(f"level must be in (0, 1); got {level}.")
    y, s, w = binary_scores(y_true, y_score, pos_label, sample_weight)
    i, fps, tps, thr, val = _best(y, s, w, objective, floor, c_fp, c_fn)
    value = float(-val[i]) if objective == "cost" else float(val[i])
    prec = float(tps[i] / (tps[i] + fps[i]))
    low = high = None
    if reps:
        rng = make_rng(random_state)
        picks = []
        for _ in range(reps):
            idx = rng.integers(0, y.size, y.size)
            try:
                j, _, _, t_b, _ = _best(y[idx], s[idx], w[idx], objective, floor, c_fp, c_fn)
            except MetricInputError:
                continue
            picks.append(t_b[j])
        if picks:
            a = (1 - lv) / 2
            low, high = (float(v) for v in np.quantile(np.asarray(picks), [a, 1 - a]))
    return ThresholdResult(
        threshold=float(thr[i]),
        objective=objective,
        value=value,
        precision=prec,
        recall=float(tps[i] / tps[-1]),
        specificity=float(1 - fps[i] / fps[-1]),
        low=low,
        high=high,
        params={
            "min_recall": min_recall,
            "min_precision": min_precision,
            "cost_fp": c_fp,
            "cost_fn": c_fn,
            "n_resamples": reps,
            "level": lv,
        },
    )
