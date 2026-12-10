"""High-level API: ``evaluate()``."""

from __future__ import annotations

import platform
from collections.abc import Callable, Sequence
from typing import Any, Optional

import numpy as np

from .classification import metrics as clf
from .classification._common import averaged
from .core.context import ClassificationContext
from .core.exceptions import InputValidationError, UnsupportedTaskError
from .core.options import MAX_DRAWS, as_float, as_int
from .core.result import EvaluationResult, MetricResult
from .core.types import ArrayLike, ZeroDivision
from .core.validation import from_data, target_type, to_numpy
from .regression import metrics as reg
from .version import __version__

__all__ = ["evaluate"]

CtxMetric = Callable[[ClassificationContext], MetricResult]


def _did_you_mean(unknown: Any, known: Any) -> str:
    import difflib

    tips = []
    for u in unknown:
        close = difflib.get_close_matches(str(u), [str(k) for k in known], n=1, cutoff=0.6)
        if close:
            tips.append(f"{u!r} → {close[0]!r}")
    return f" Did you mean {', '.join(tips)}?" if tips else ""


def _classification_registry(
    average: Optional[str], pos_label: Any, zero_division: ZeroDivision
) -> dict[str, tuple[CtxMetric, bool]]:
    """metric id -> (function of a shared context, needs probabilities)."""

    def avg(fn: Any, metric: str, name: str) -> CtxMetric:
        return lambda ctx: averaged(
            ctx,
            fn,
            metric=metric,
            name=name,
            average=average,
            pos_label=pos_label,
            zero_division=zero_division,
        )

    return {
        "accuracy": (clf._accuracy, False),
        "balanced_accuracy": (clf._balanced_accuracy, False),
        "precision": (avg(clf._precision, "precision", "Precision"), False),
        "recall": (avg(clf._recall, "recall", "Recall"), False),
        "f1": (avg(clf._fbeta_fn(1.0), "f1", "F1"), False),
        "specificity": (avg(clf._specificity, "specificity", "Specificity"), False),
        "npv": (avg(clf._npv, "npv", "NPV"), False),
        "jaccard": (avg(clf._jaccard, "jaccard", "Jaccard"), False),
        "mcc": (lambda ctx: clf._mcc(ctx, zero_division), False),
        "cohen_kappa": (lambda ctx: clf._cohen_kappa(ctx, None, zero_division), False),
        "hamming_loss": (_hamming, False),
        "roc_auc": (lambda ctx: clf._roc_auc(ctx, average=average, pos_label=pos_label), True),
        "average_precision": (
            lambda ctx: clf._average_precision(ctx, average=average, pos_label=pos_label),
            True,
        ),
        "log_loss": (lambda ctx: clf._log_loss(ctx, pos_label), True),
        "brier_score": (lambda ctx: clf._brier(ctx, pos_label), True),
    }


def _hamming(ctx: ClassificationContext) -> MetricResult:
    if ctx.target_type == "multilabel":
        if ctx.y_pred is None:
            raise InputValidationError("y_pred is required for this metric.")
        wrong = (ctx.y_true != ctx.y_pred).mean(axis=1)
    else:
        wrong = (ctx.true_idx != ctx.pred_idx).astype(float)
    return MetricResult("hamming_loss", "Hamming loss", float(np.average(wrong, weights=ctx.weights)))


_DEFAULT_SINGLE = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "mcc",
    "cohen_kappa",
]
_DEFAULT_MULTILABEL = ["accuracy", "hamming_loss", "precision", "recall", "f1", "jaccard"]
_DEFAULT_PROB = ["roc_auc", "average_precision", "log_loss", "brier_score"]
_DEFAULT_PROB_MULTILABEL = ["roc_auc", "average_precision"]

_REGRESSION: dict[str, Callable[..., MetricResult]] = {
    "mae": reg.mae,
    "mse": reg.mse,
    "rmse": reg.rmse,
    "r2": reg.r2,
    "explained_variance": reg.explained_variance,
    "median_absolute_error": reg.median_absolute_error,
    "max_error": reg.max_error,
    "mean_bias_error": reg.mean_bias_error,
    "mape": reg.mape,
    "smape": reg.smape,
    "msle": reg.msle,
    "rmsle": reg.rmsle,
    "rae": reg.rae,
    "rse": reg.rse,
    "huber_loss": reg.huber_loss,
    "quantile_loss": reg.quantile_loss,
}
_DEFAULT_REGRESSION = [
    "mae",
    "mse",
    "rmse",
    "r2",
    "explained_variance",
    "median_absolute_error",
    "max_error",
    "mean_bias_error",
]
_NO_WEIGHTS = {"max_error"}


def _column(v: Any) -> Any:
    """``v`` as a 1-D array when it is a single column of shape (n, 1); otherwise unchanged."""
    if v is None or (isinstance(v, (list, tuple)) and not (v and isinstance(v[0], (list, tuple)))):
        return v
    shape = getattr(v, "shape", None)
    if shape is None:
        shape = np.shape(v)
    if len(shape) == 2 and shape[1] == 1:
        return np.asarray(v).reshape(-1)
    return v


def _infer_task(y_true: ArrayLike, y_prob: Optional[ArrayLike], y_pred: Optional[ArrayLike] = None) -> str:
    if y_prob is not None:
        return "classification"
    yt = to_numpy(y_true, "y_true", allow_2d=True)
    if target_type(yt) == "continuous":
        return "regression"
    if y_pred is not None and yt.dtype.kind in "iuf":
        yp = to_numpy(y_pred, "y_pred", allow_2d=True)
        if yp.dtype.kind == "f" and target_type(yp) == "continuous":
            # Integer-valued truth with non-integer predictions: regression, unless the predictions look like
            # probabilities of a 0/1 outcome, which belong in y_prob.
            finite = yp[np.isfinite(yp)]
            if set(np.unique(yt).tolist()) <= {0, 1} and finite.size and finite.min() >= 0 and finite.max() <= 1:
                raise InputValidationError(
                    "y_pred holds values between 0 and 1 for a 0/1 outcome; pass probabilities as y_prob=..., "
                    "or set task='regression'."
                )
            return "regression"
    return "classification"


def evaluate(
    y_true: ArrayLike,
    y_pred: Optional[ArrayLike] = None,
    *,
    y_prob: Optional[ArrayLike] = None,
    task: Optional[str] = None,
    metrics: Optional[Sequence[str]] = None,
    average: Optional[str] = "auto",
    labels: Optional[ArrayLike] = None,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    zero_division: ZeroDivision = "warn",
    ci: Any = "analytic",
    level: float = 0.95,
    baseline_pred: Optional[ArrayLike] = None,
    baseline_prob: Optional[ArrayLike] = None,
    n_resamples: int = 1000,
    random_state: Optional[int] = 0,
    clusters: Optional[ArrayLike] = None,
    data: Any = None,
    progress: bool = False,
) -> EvaluationResult:
    """Evaluate predictions with a standard set of metrics (or the ``metrics`` you name), with confidence
    intervals and, given a baseline, paired significance tests against it.

    The task is inferred when omitted: probabilities or integer/string labels mean classification, non-integer
    numbers mean regression. Inputs are validated once and shared intermediate results (the confusion matrix)
    are computed once for all metrics.

    >>> import evalsuite as es
    >>> r = es.evaluate([0, 1, 1, 0], [0, 1, 0, 0])
    >>> round(r["accuracy"], 2)
    0.75

    Intervals (``level``, 95% by default) are in each metric's ``params`` (``ci_low``, ``ci_high``,
    ``ci_method``) and in every summary and export. ``ci="analytic"`` (default, no extra cost) gives closed-form
    intervals where a standard one exists: Wilson for accuracy / precision / recall / specificity / NPV, DeLong
    for binary ROC AUC, Student-t for mean losses (Brier, log loss, MAE, MSE, RMSE, mean bias).
    ``ci="bootstrap"`` gives paired percentile-bootstrap intervals for every metric (``n_resamples``, seeded by
    ``random_state``); ``ci=False`` turns them off. ``baseline_pred`` / ``baseline_prob`` (e.g. the current model)
    add the difference, its interval and a paired test per metric (McNemar for accuracy, DeLong for ROC AUC,
    paired bootstrap otherwise; Holm-adjusted), as ``baseline_*`` params and ``result.comparison``.
    ``clusters`` (one id per observation, e.g. the patient of each scan or the document of each question) makes
    every interval and baseline test a cluster bootstrap that resamples whole clusters; ordinary intervals are
    too narrow when observations within a cluster are correlated.

    With ``data`` (a pandas or Polars DataFrame), the array arguments may be column names:
    ``es.evaluate("label", "pred", y_prob="prob", data=df)``. ``progress=True`` shows a progress bar (tqdm when
    installed) while bootstrap intervals and baseline tests are computed.
    """
    if data is not None:
        y_true, y_pred, y_prob, sample_weight, baseline_pred, baseline_prob, clusters = (
            from_data(data, v, k)
            for v, k in (
                (y_true, "y_true"),
                (y_pred, "y_pred"),
                (y_prob, "y_prob"),
                (sample_weight, "sample_weight"),
                (baseline_pred, "baseline_pred"),
                (baseline_prob, "baseline_prob"),
                (clusters, "clusters"),
            )
        )
    level = as_float(level, "level", finite=False)
    n_resamples = as_int(n_resamples, "n_resamples", minimum=1, maximum=MAX_DRAWS)
    if isinstance(y_true, (list, tuple)) and y_true and isinstance(y_true[0], dict):
        raise UnsupportedTaskError(
            "y_true looks like object detection annotations (one dict per image); use "
            "evalsuite.detection_report(y_true, y_pred) or evalsuite.mean_average_precision(...)."
        )
    if np.ndim(y_true) >= 3:
        raise UnsupportedTaskError(
            "y_true has 3 or more dimensions, which looks like segmentation masks (images first); use "
            "evalsuite.segmentation_report(y_true, y_pred) or evalsuite.dice / evalsuite.iou."
        )
    # A single column (n, 1), e.g. a one-column DataFrame or a reshaped array, is a plain vector.
    y_true, y_pred, y_prob, baseline_pred, baseline_prob = (
        _column(v) for v in (y_true, y_pred, y_prob, baseline_pred, baseline_prob)
    )
    task = task or _infer_task(y_true, y_prob, y_pred)
    if task == "classification":
        result = _evaluate_classification(
            y_true, y_pred, y_prob, metrics, average, labels, pos_label, sample_weight, zero_division
        )
    elif task == "regression":
        if y_pred is None:
            raise InputValidationError("Regression evaluation needs y_pred.")
        result = _evaluate_regression(y_true, y_pred, metrics, sample_weight)
    else:
        raise UnsupportedTaskError("task must be 'classification' or 'regression' in EvalSuite 0.1.")
    from ._evalci import attach
    from .core.progress import progress_scope

    with progress_scope(progress, "EvalSuite evaluate"):
        return attach(
            result,
            y_true,
            y_pred,
            y_prob,
            ci=ci,
            level=level,
            baseline_pred=baseline_pred,
            baseline_prob=baseline_prob,
            n_resamples=n_resamples,
            random_state=random_state,
            sample_weight=sample_weight,
            clusters=clusters,
        )


def _metadata(**extra: Any) -> dict[str, Any]:
    return {
        "evalsuite_version": __version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        **extra,
    }


def _evaluate_classification(
    y_true: ArrayLike,
    y_pred: Optional[ArrayLike],
    y_prob: Optional[ArrayLike],
    metrics: Optional[Sequence[str]],
    average: Optional[str],
    labels: Optional[ArrayLike],
    pos_label: Any,
    sample_weight: Optional[ArrayLike],
    zero_division: ZeroDivision,
) -> EvaluationResult:
    if y_pred is None and y_prob is None:
        raise InputValidationError("Classification evaluation needs y_pred, y_prob, or both.")
    ctx = ClassificationContext(y_true, y_pred, y_prob=y_prob, labels=labels, sample_weight=sample_weight)
    registry = _classification_registry(average, pos_label, zero_division)
    if metrics is None:
        multilabel = ctx.target_type == "multilabel"
        names = [] if y_pred is None else list(_DEFAULT_MULTILABEL if multilabel else _DEFAULT_SINGLE)
        if y_prob is not None:
            names += _DEFAULT_PROB_MULTILABEL if multilabel else _DEFAULT_PROB
    else:
        names = list(metrics)
        unknown = [m for m in names if m not in registry]
        if unknown:
            raise InputValidationError(
                f"Unknown classification metric(s): {', '.join(unknown)}.{_did_you_mean(unknown, registry)} "
                f"Available: {', '.join(registry)}."
            )
    out: dict[str, MetricResult] = {}
    for name in names:
        fn, needs_prob = registry[name]
        if needs_prob and y_prob is None:
            raise InputValidationError(f"Metric '{name}' needs y_prob (predicted probabilities).")
        if not needs_prob and y_pred is None:
            raise InputValidationError(f"Metric '{name}' needs y_pred (predicted labels).")
        out[name] = fn(ctx)
    cm = None if ctx.target_type == "multilabel" or y_pred is None else ctx.confusion_matrix
    support = None
    if cm is not None and sample_weight is None:  # true examples per class, from the matrix already computed
        support = dict(zip(ctx.labels.tolist(), np.asarray(cm).sum(axis=1).astype(int).tolist()))
    return EvaluationResult(
        task="classification",
        metrics=out,
        n_samples=ctx.n,
        target_type=ctx.target_type,
        labels=tuple(ctx.labels.tolist()),
        confusion_matrix=cm,
        metadata=_metadata(
            average=average,
            zero_division=zero_division,
            weighted=sample_weight is not None,
            notes=_notes(ctx.n, out, support),
        ),
    )


def _notes(n: int, metrics: dict[str, MetricResult], support: Optional[dict[Any, int]] = None) -> tuple[str, ...]:
    """Plain-language cautions about results that are easy to over-read: a small test set, rare classes and
    undefined metrics. Shown under the summary and kept in ``metadata["notes"]``; the numbers are unchanged."""
    notes = []
    if n < 30:
        notes.append(f"Small test set (n={n}): intervals are wide, so small differences are not meaningful.")
    rare = [f"{k!r} ({v})" for k, v in (support or {}).items() if 0 < v < 5]
    if rare and n >= 2:
        notes.append(f"Few true examples for {', '.join(rare[:5])}: per-class scores for these are unreliable.")
    undefined = [
        m.name
        for m in metrics.values()
        if not isinstance(m.value, np.ndarray) and isinstance(m.value, float) and m.value != m.value
    ]
    if undefined:
        notes.append(f"Undefined on this data (NaN): {', '.join(undefined)}.")
    return tuple(notes)


def _evaluate_regression(
    y_true: ArrayLike, y_pred: ArrayLike, metrics: Optional[Sequence[str]], sample_weight: Optional[ArrayLike]
) -> EvaluationResult:
    yt = to_numpy(y_true, "y_true", allow_2d=True)
    multi = yt.ndim == 2
    if metrics is None:
        names = [m for m in _DEFAULT_REGRESSION if not (multi and m == "max_error")]
    else:
        names = list(metrics)
        unknown = [m for m in names if m not in _REGRESSION]
        if unknown:
            raise InputValidationError(
                f"Unknown regression metric(s): {', '.join(unknown)}.{_did_you_mean(unknown, _REGRESSION)} "
                f"Available: {', '.join(_REGRESSION)}."
            )
    out: dict[str, MetricResult] = {}
    shared = reg._Inputs(y_true, y_pred, sample_weight)  # validate once for every metric
    token = reg._SHARED.set((id(y_true), id(y_pred), id(sample_weight), shared))
    try:
        _regression_loop(names, out, y_true, y_pred, sample_weight)
    finally:
        reg._SHARED.reset(token)
    return EvaluationResult(
        task="regression",
        metrics=out,
        n_samples=yt.shape[0],
        target_type="continuous",
        metadata=_metadata(
            weighted=sample_weight is not None, outputs=yt.shape[1] if multi else 1, notes=_notes(yt.shape[0], out)
        ),
    )


def _regression_loop(
    names: list[str],
    out: dict[str, MetricResult],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sample_weight: Optional[ArrayLike],
) -> None:
    for name in names:
        fn = _REGRESSION[name]
        if name in _NO_WEIGHTS:
            if sample_weight is not None:
                raise InputValidationError(f"Metric '{name}' does not support sample_weight.")
            out[name] = fn(y_true, y_pred)
        else:
            out[name] = fn(y_true, y_pred, sample_weight=sample_weight)
