"""Publication-ready plots (optional dependency: ``pip install "evalsuite-python[plot]"``).

Every function draws on ``ax`` (or a new figure), returns the matplotlib ``Axes`` and computes its numbers
with EvalSuite's own metrics, so the plot and the reported values always agree. Several models can be passed
as a dict ``{name: values}``; they get distinct colours *and* line styles, so plots stay readable in
greyscale. Matplotlib is imported only when a plot function is called.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional, Union, cast

import numpy as np

from .core.exceptions import InputValidationError, OptionalDependencyError
from .core.options import make_rng
from .core.types import ArrayLike

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from .stats.compare import ComparisonResult

__all__ = [
    "calibration",
    "comparison",
    "confusion_matrix",
    "decision_curve",
    "detection_pr",
    "per_class",
    "pr",
    "residuals",
    "roc",
    "segmentation",
]

Scores = Union[ArrayLike, Mapping[str, ArrayLike]]
_STYLES = ("-", "--", "-.", ":")
_MARKERS = ("o", "s", "^", "D", "v", "P")


def _plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise OptionalDependencyError("matplotlib", "plot", "Plotting") from exc
    return plt


def _axes(ax: Optional[Axes], figsize: tuple[float, float] = (5.0, 4.2)) -> Axes:
    if ax is not None:
        return ax
    _, new_ax = _plt().subplots(figsize=figsize, layout="constrained")
    return cast("Axes", new_ax)


def _models(values: Scores, label: Optional[str]) -> list[tuple[Optional[str], Any]]:
    if isinstance(values, Mapping):
        if not values:
            raise InputValidationError("Pass at least one model.")
        return [(str(k), v) for k, v in values.items()]
    return [(label, values)]


def _style(i: int) -> dict[str, Any]:
    return {"linestyle": _STYLES[i % len(_STYLES)], "linewidth": 1.8}


def roc(
    y_true: ArrayLike,
    y_prob: Scores,
    *,
    ax: Optional[Axes] = None,
    label: Optional[str] = None,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    chance: bool = True,
) -> Axes:
    """ROC curve(s) for binary probabilities, with the AUC in the legend.

    ``y_prob``: P(positive) for one model, or ``{name: probabilities}`` for several.
    """
    from .classification.metrics import roc_auc, roc_curve

    ax = _axes(ax)
    for i, (name, prob) in enumerate(_models(y_prob, label)):
        fpr, tpr, _ = roc_curve(y_true, prob, pos_label=pos_label, sample_weight=sample_weight)
        auc = float(roc_auc(y_true, prob, pos_label=pos_label, sample_weight=sample_weight))
        ax.plot(
            fpr, tpr, drawstyle="steps-post", label=f"{name + ': ' if name else ''}AUC = {auc:.3f}", **_style(i)
        )
    if chance:
        ax.plot([0, 1], [0, 1], color="0.6", linewidth=1, linestyle=":", label="chance")
    ax.set(
        xlabel="False positive rate (1 − specificity)",
        ylabel="True positive rate (sensitivity)",
        title="ROC curve",
        xlim=(-0.01, 1.01),
        ylim=(-0.01, 1.01),
    )
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False)
    return ax


def pr(
    y_true: ArrayLike,
    y_prob: Scores,
    *,
    ax: Optional[Axes] = None,
    label: Optional[str] = None,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    chance: bool = True,
) -> Axes:
    """Precision-recall curve(s) with average precision in the legend; the chance line is the prevalence."""
    from .classification.metrics import _binary_target, _ctx, average_precision, pr_curve

    ax = _axes(ax)
    for i, (name, prob) in enumerate(_models(y_prob, label)):
        prec, rec, _ = pr_curve(y_true, prob, pos_label=pos_label, sample_weight=sample_weight)
        ap = float(average_precision(y_true, prob, pos_label=pos_label, sample_weight=sample_weight))
        ax.plot(
            rec, prec, drawstyle="steps-post", label=f"{name + ': ' if name else ''}AP = {ap:.3f}", **_style(i)
        )
    if chance:
        first = _models(y_prob, label)[0][1]
        ctx = _ctx(y_true, None, y_prob=first, sample_weight=sample_weight)
        prevalence = float(np.average(_binary_target(ctx, pos_label), weights=ctx.weights))
        ax.axhline(prevalence, color="0.6", linewidth=1, linestyle=":", label=f"chance ({prevalence:.2f})")
    ax.set(
        xlabel="Recall (sensitivity)",
        ylabel="Precision (PPV)",
        title="Precision-recall curve",
        xlim=(-0.01, 1.01),
        ylim=(-0.01, 1.03),
    )
    ax.legend(loc="lower left", frameon=False)
    return ax


def confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    ax: Optional[Axes] = None,
    labels: Optional[ArrayLike] = None,
    normalize: Optional[str] = None,
    sample_weight: Optional[ArrayLike] = None,
    cmap: str = "Blues",
    colorbar: bool = True,
) -> Axes:
    """Annotated confusion matrix (rows: true, columns: predicted). ``normalize``: None, "true", "pred", "all"."""
    from .classification.metrics import confusion_matrix as cm_fn
    from .core.validation import resolve_labels, to_numpy

    cm = np.asarray(cm_fn(y_true, y_pred, labels=labels, sample_weight=sample_weight, normalize=normalize))  # type: ignore[arg-type]
    names = (
        to_numpy(labels, "labels")
        if labels is not None
        else resolve_labels(to_numpy(y_true, "y_true"), to_numpy(y_pred, "y_pred"), None)
    ).tolist()
    k = cm.shape[0]
    ax = _axes(ax, (max(3.6, 0.7 * k + 2.4), max(3.2, 0.7 * k + 1.8)))
    image = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1 if normalize else None)
    threshold = (cm.max() + cm.min()) / 2
    integral = normalize is None and np.all(np.mod(cm, 1) == 0)
    for i in range(k):
        for j in range(k):
            text = f"{int(cm[i, j])}" if integral else f"{cm[i, j]:.2f}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if cm[i, j] > threshold else "black",
            )
    ax.set(
        xticks=range(k),
        yticks=range(k),
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion matrix" + (f" (normalised by {normalize})" if normalize else ""),
    )
    if colorbar:
        ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return ax


def calibration(
    y_true: ArrayLike,
    y_prob: Scores,
    *,
    ax: Optional[Axes] = None,
    label: Optional[str] = None,
    n_bins: int = 10,
    strategy: str = "uniform",
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    legend_loc: str = "below",
) -> Axes:
    """Reliability diagram: observed frequency against mean predicted probability per bin, with ECE and Brier
    score in the legend; the diagonal is perfect calibration.

    ``legend_loc="below"`` (default) puts the legend under the axes so it never covers the curves; any
    matplotlib location (e.g. ``"upper left"``) places it inside instead."""
    from .classification.metrics import brier_score, calibration_curve, expected_calibration_error

    ax = _axes(ax)
    ax.plot([0, 1], [0, 1], color="0.6", linewidth=1, linestyle=":", label="perfect calibration")
    kw = {"n_bins": n_bins, "strategy": strategy, "pos_label": pos_label, "sample_weight": sample_weight}
    for i, (name, prob) in enumerate(_models(y_prob, label)):
        frac, mean_p, _ = calibration_curve(y_true, prob, **kw)
        ece = float(expected_calibration_error(y_true, prob, **kw))
        brier = float(brier_score(y_true, prob, pos_label=pos_label, sample_weight=sample_weight))
        ax.plot(
            mean_p,
            frac,
            marker=_MARKERS[i % len(_MARKERS)],
            markersize=4,
            label=f"{name + ': ' if name else ''}ECE = {ece:.3f}, Brier = {brier:.3f}",
            **_style(i),
        )
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed frequency of positives",
        title="Calibration",
        xlim=(-0.01, 1.01),
        ylim=(-0.01, 1.01),
    )
    ax.set_aspect("equal")
    if legend_loc == "below":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize="small")
    else:
        ax.legend(loc=legend_loc, frameon=False)  # type: ignore[call-overload]
    return ax


def residuals(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    ax: Optional[Axes] = None,
    kind: str = "residuals",
) -> Axes:
    """Regression diagnostics. ``kind="residuals"``: residual (predicted − true) against predicted value;
    ``kind="predicted"``: predicted against true with the identity line. RMSE and R² in the title."""
    from .regression.metrics import _Inputs, r2, rmse

    inp = _Inputs(y_true, y_pred, None)
    if inp.multi:
        raise InputValidationError("residuals() plots single-output targets; pass one output column at a time.")
    yt, yp = inp.y_true[:, 0], inp.y_pred[:, 0]
    ax = _axes(ax)
    stats = f"RMSE = {float(rmse(yt, yp)):.3g}, R² = {float(r2(yt, yp)):.3f}"
    if kind == "residuals":
        ax.scatter(yp, yp - yt, s=14, alpha=0.7, edgecolors="none")
        ax.axhline(0, color="0.4", linewidth=1)
        ax.set(xlabel="Predicted value", ylabel="Residual (predicted − true)", title=f"Residuals ({stats})")
    elif kind == "predicted":
        lo, hi = float(min(np.min(yt), np.min(yp))), float(max(np.max(yt), np.max(yp)))
        ax.scatter(yt, yp, s=14, alpha=0.7, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], color="0.4", linewidth=1, linestyle=":", label="y = x")
        ax.set(xlabel="True value", ylabel="Predicted value", title=f"Predicted vs true ({stats})")
        ax.legend(loc="upper left", frameon=False)
    else:
        raise InputValidationError("kind must be 'residuals' or 'predicted'.")
    return ax


def comparison(
    result: ComparisonResult,
    *,
    metrics: Optional[list[str]] = None,
    ax: Optional[Axes] = None,
) -> Axes:
    """Forest plot of an :func:`evalsuite.compare` result: each model's estimate with its confidence interval,
    grouped by metric; the best model per metric is drawn filled."""
    names = list(metrics or result.metrics)
    unknown = [m for m in names if m not in result.metrics]
    if unknown:
        raise InputValidationError(f"Metric(s) {unknown} were not compared. Compared: {list(result.metrics)}.")
    rows = [(m, model) for m in names for model in result.models]
    ax = _axes(ax, (6.0, max(2.5, 0.38 * len(rows) + 1.2)))
    for y_pos, (metric, model) in enumerate(rows):
        est = result.estimate(model, metric)
        best = result.best(metric) == model
        ax.errorbar(
            est["estimate"],
            y_pos,
            xerr=[[est["estimate"] - est["low"]], [est["high"] - est["estimate"]]],
            fmt="o",
            capsize=3,
            color="C0",
            markerfacecolor="C0" if best else "white",
            markersize=6,
        )
    ax.set_yticks(range(len(rows)), [f"{metric} · {model}" for metric, model in rows])
    ax.invert_yaxis()
    level = round(result.settings["level"] * 100, 6)
    ax.set(xlabel=f"Estimate with {level:g}% CI (filled: best per metric)", title="Model comparison")
    ax.grid(axis="x", color="0.9")
    return ax


def decision_curve(
    y_true: ArrayLike,
    y_prob: Scores,
    *,
    ax: Optional[Axes] = None,
    label: Optional[str] = None,
    thresholds: Optional[ArrayLike] = None,
    pos_label: Any = None,
    sample_weight: Optional[ArrayLike] = None,
    ylim: Optional[tuple[float, float]] = None,
) -> Axes:
    """Decision curve: net benefit against threshold probability for each model, with *treat all* and
    *treat none* references (Vickers & Elkin 2006). Values come from :func:`evalsuite.decision_curve`.

    By default the y-axis runs from a little below 0 to a little above the prevalence, where the
    clinically meaningful part of the curve lies; pass ``ylim`` to change it."""
    from .clinical.report import decision_curve as _dc

    models = dict(_models(y_prob, label))
    names = [n if n is not None else "model" for n in models]
    dc = _dc(
        y_true,
        dict(zip(names, models.values())),
        thresholds=thresholds,
        pos_label=pos_label,
        sample_weight=sample_weight,
    )
    ax = _axes(ax)
    t = dc.thresholds
    for i, name in enumerate(dc.net_benefit):
        ax.plot(t, dc.net_benefit[name], label=name, **_style(i))
    ax.plot(t, dc.treat_all, color="0.45", linewidth=1.2, linestyle="--", label="treat all")
    ax.plot(t, dc.treat_none, color="0.2", linewidth=1.2, linestyle=":", label="treat none")
    top = max(dc.prevalence, max(float(np.nanmax(v)) for v in dc.net_benefit.values()))
    ax.set(
        xlabel="Threshold probability",
        ylabel="Net benefit",
        title="Decision curve",
        xlim=(float(t[0]), float(t[-1])),
        ylim=ylim if ylim is not None else (-0.05 * max(top, 0.05), top * 1.1 + 0.01),
    )
    ax.legend(loc="upper right", frameon=False)
    return ax


def per_class(
    result: Any,
    *,
    ax: Optional[Axes] = None,
    class_names: Optional[Mapping[Any, str]] = None,
    sort: bool = False,
    metric: str = "dice",
) -> Axes:
    """Horizontal bar chart of per-class scores, with the macro mean as a reference line.

    ``result`` is any metric computed with ``average=None`` (e.g. ``es.iou(..., average=None)`` or
    ``es.f1(..., average=None)``), a :class:`SegmentationReport` (``metric`` picks the column: ``"dice"``,
    ``"iou"``, ``"boundary_iou"``, ``"hd95"`` or ``"assd"``) or a :class:`DetectionReport` (AP per class).
    Undefined classes (NaN) are labelled "n/a"."""
    rows = getattr(result, "rows", None)
    if isinstance(rows, tuple) and rows and "class" in rows[0]:
        if metric not in rows[0]:
            raise InputValidationError(
                f"Unknown metric {metric!r}; use one of dice, iou, boundary_iou, hd95, assd."
            )
        values = np.array([r[metric] for r in rows], dtype=np.float64)
        labels: list[Any] = [r["class"] for r in rows]
        default_names = [str(r["name"]) for r in rows]
        title = {"iou": "IoU", "boundary_iou": "Boundary IoU", "hd95": "HD95", "assd": "ASSD"}.get(metric, "Dice")
    elif isinstance(getattr(result, "per_class", None), Mapping):
        labels = list(result.per_class)
        values = np.array([result.per_class[c] for c in labels], dtype=np.float64)
        default_names = [str(c) for c in labels]
        title = "AP@[.50:.95]"
    elif isinstance(getattr(result, "value", None), np.ndarray) and result.labels is not None:
        values = np.asarray(result.value, dtype=np.float64)
        labels = list(result.labels)
        default_names = [str(c) for c in labels]
        title = result.name
    else:
        raise InputValidationError(
            "per_class() needs a per-class result (a metric computed with average=None) "
            "or a segmentation or detection report."
        )
    names = [str(class_names.get(c, d)) if class_names else d for c, d in zip(labels, default_names)]
    order = np.argsort(np.nan_to_num(values, nan=-np.inf)) if sort else np.arange(values.size)[::-1]
    ax = _axes(ax, (5.0, max(2.4, 0.38 * values.size + 1.2)))
    finite = np.isfinite(values)
    ax.barh(np.arange(values.size), np.where(finite, values, 0)[order], color="#2a6fb0")
    for y, i in enumerate(order):
        ax.text(
            values[i] if finite[i] else 0,
            y,
            f" {values[i]:.3f}" if finite[i] else " n/a",
            va="center",
            fontsize=8,
        )
    if finite.any():
        ax.axvline(float(np.nanmean(values[finite])), color="0.3", linestyle="--", linewidth=1, label="macro mean")
        ax.legend(loc="lower right", frameon=False)
    ax.set(yticks=np.arange(values.size), yticklabels=[names[i] for i in order], xlabel=title)
    ax.set_title(f"{title} per class")
    upper = float(np.nanmax(values[finite])) if finite.any() else 1.0
    ax.set_xlim(0, max(1.0, upper * 1.15) if upper <= 1 else upper * 1.15)
    return ax


def segmentation(
    image: Optional[ArrayLike],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    ax: Optional[Axes] = None,
    alpha: float = 0.45,
    class_names: Optional[Mapping[int, str]] = None,
    ignore_index: Optional[int] = None,
) -> Axes:
    """One image with the predicted mask as a colour overlay and the true class boundaries as contours, so
    over- and under-segmentation are visible at a glance. Dice and IoU (macro, excluding background) are in
    the title. ``image`` may be None (masks only), grey-scale or RGB."""
    from .vision.segmentation import dice as dice_fn
    from .vision.segmentation import iou as iou_fn

    plt = _plt()
    t = np.asarray(y_true)
    pr = np.asarray(y_pred)
    if t.ndim != 2 or t.shape != pr.shape:
        raise InputValidationError(
            "segmentation() plots one 2-D image: y_true and y_pred must be equal 2-D masks."
        )
    ax = _axes(ax, (5.0, 5.0 * t.shape[0] / max(t.shape[1], 1)))
    if image is not None:
        img = np.asarray(image)
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    else:
        ax.imshow(np.ones(t.shape), cmap="gray", vmin=0, vmax=1)
    classes = sorted(
        int(c) for c in np.unique(np.concatenate([t.ravel(), pr.ravel()])) if c != 0 and c != ignore_index
    )
    cmap = plt.get_cmap("tab10")
    overlay = np.zeros((*t.shape, 4))
    for i, c in enumerate(classes):
        color = cmap(i % 10)
        overlay[pr == c] = (*color[:3], alpha)
        if np.any(t == c):
            ax.contour((t == c).astype(float), levels=[0.5], colors=[color[:3]], linewidths=1.6)
        ax.plot(
            [],
            [],
            color=color[:3],
            linewidth=6,
            alpha=0.6,
            label=str(class_names.get(c, c)) if class_names else str(c),
        )
    ax.imshow(overlay)
    if classes:
        d = float(dice_fn(t, pr, ignore_index=ignore_index, include_background=False))
        j = float(iou_fn(t, pr, ignore_index=ignore_index, include_background=False))
        ax.set_title(f"Prediction (fill) vs truth (outline): Dice {d:.3f}, IoU {j:.3f}", fontsize=9)
        ax.legend(loc="upper right", fontsize=7, frameon=True, title="class", title_fontsize=7)
    ax.set_axis_off()
    return ax


def detection_pr(
    y_true: Any,
    y_pred: Any,
    *,
    ax: Optional[Axes] = None,
    iou_threshold: float = 0.5,
    box_format: str = "xyxy",
    class_names: Optional[Mapping[int, str]] = None,
    max_classes: int = 10,
) -> Axes:
    """Precision-recall curves per class for object detection (COCO 101-point interpolation) at one IoU
    threshold, with each class's AP in the legend; classes beyond ``max_classes`` (by AP) are omitted."""
    from .vision.detection import detection_pr_curve

    curves = detection_pr_curve(y_true, y_pred, iou_threshold=iou_threshold, box_format=box_format)  # type: ignore[arg-type]
    if not curves:
        raise InputValidationError("No class has ground-truth boxes; nothing to plot.")
    ranked = sorted(curves.items(), key=lambda kv: -float(np.mean(kv[1][1])))[:max_classes]
    ax = _axes(ax)
    for i, (c, (rc, pr)) in enumerate(ranked):
        name = class_names.get(c, str(c)) if class_names else str(c)
        ax.plot(rc, pr, label=f"{name}: AP = {float(np.mean(pr)):.3f}", **_style(i))
    m = float(np.mean([np.mean(p) for _, (_, p) in curves.items()]))
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"Detection PR curves @IoU {iou_threshold:g} (mAP = {m:.3f})",
        xlim=(0, 1.01),
        ylim=(0, 1.02),
    )
    ax.legend(loc="lower left", frameon=False, fontsize="small")
    return ax


# ---------------------------------------------------------------- v0.4.0: preferences and text
def _rating_fit(method: str, rows: list[Any]) -> Any:
    from .text.judge import bradley_terry, elo_ratings

    if method == "bradley_terry":
        return bradley_terry(rows, scale="elo")
    if method == "elo":
        return elo_ratings(rows)
    raise InputValidationError("method must be 'bradley_terry' or 'elo'.")


def ratings(
    comparisons: Any,
    *,
    method: str = "bradley_terry",
    n_resamples: int = 200,
    level: float = 0.95,
    random_state: Optional[int] = 0,
    ax: Optional[Axes] = None,
) -> Axes:
    """Leaderboard of model ratings from pairwise ``(model_a, model_b, outcome)`` comparisons, with percentile
    bootstrap intervals over comparisons (Chatbot Arena style). ``method``: ``"bradley_terry"`` (Elo scale) or
    ``"elo"`` (online Elo). Resamples on which the Bradley–Terry fit does not exist are skipped and counted in
    the x-axis label."""
    rows = list(comparisons)
    point = _rating_fit(method, rows)
    names = list(point.labels or ())
    est = np.asarray(point.value, dtype=float)
    rng = make_rng(random_state)
    boot, failed = [], 0
    for _ in range(int(n_resamples)):
        sample = [rows[i] for i in rng.integers(0, len(rows), len(rows))]
        try:
            r = _rating_fit(method, sample)
        except InputValidationError:
            failed += 1
            continue
        lookup = dict(zip(r.labels or (), np.asarray(r.value, dtype=float)))
        boot.append([lookup.get(n, np.nan) for n in names])
    order = np.argsort(est)
    ax = _axes(ax, (5.5, max(2.6, 0.45 * len(names) + 1.2)))
    y = np.arange(len(names))
    if boot:
        b = np.asarray(boot)
        a = (1 - level) / 2
        lo, hi = np.nanquantile(b, a, axis=0), np.nanquantile(b, 1 - a, axis=0)
        ax.errorbar(
            est[order],
            y,
            xerr=[est[order] - lo[order], hi[order] - est[order]],
            fmt="o",
            color="#2a6fb0",
            ecolor="0.45",
            capsize=3,
        )
    else:
        ax.plot(est[order], y, "o", color="#2a6fb0")
    ax.set_yticks(y, [str(names[i]) for i in order])
    title = "Bradley–Terry rating" if method == "bradley_terry" else "Elo rating"
    note = f"{int(level * 100)}% bootstrap CI, {len(boot)} resamples" + (f", {failed} skipped" if failed else "")
    ax.set(xlabel=f"{title} ({note})", title=f"{title}s from {len(rows)} comparisons")
    ax.grid(axis="x", alpha=0.3)
    return ax


def win_matrix(comparisons: Any, *, ax: Optional[Axes] = None, annotate: bool = True) -> Axes:
    """Heatmap of pairwise win rates: cell (row, column) is how often the row model beat the column model (ties
    count half); blank where the two were never compared."""
    from .text.judge import _comparisons

    names, rows = _comparisons(comparisons)
    m = len(names)
    wins, games = np.zeros((m, m)), np.zeros((m, m))
    for a, b, o in rows:
        wins[a, b] += o
        wins[b, a] += 1 - o
        games[a, b] += 1
        games[b, a] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(games > 0, wins / np.where(games > 0, games, 1), np.nan)
    order = np.argsort(-np.nanmean(np.where(np.eye(m, dtype=bool), np.nan, rate), axis=1))  # strongest first
    rate = rate[np.ix_(order, order)]
    names = [names[i] for i in order]
    ax = _axes(ax, (1.2 + 0.7 * m, 0.9 + 0.6 * m))
    im = ax.imshow(rate, cmap="RdBu", vmin=0, vmax=1)
    ax.set_xticks(range(m), [str(n) for n in names], rotation=45, ha="right")
    ax.set_yticks(range(m), [str(n) for n in names])
    if annotate:
        for i in range(m):
            for j in range(m):
                if not np.isnan(rate[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{rate[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if abs(rate[i, j] - 0.5) > 0.3 else "black",
                    )
    ax.figure.colorbar(im, ax=ax, label="win rate (row vs column)")
    ax.set_title("Pairwise win rates")
    return ax


def text_scores(
    references: Any,
    predictions: Mapping[str, Any],
    *,
    metric: Any = "token_f1",
    ax: Optional[Axes] = None,
    **metric_kwargs: Any,
) -> Axes:
    """Distribution of a per-example text metric for several systems (box plots with the mean marked), e.g.
    ``metric="rouge_l"``, ``"token_f1"``, ``"meteor"``, ``"sentence_bleu"`` or ``"bertscore"`` (with
    embeddings). Pair it with ``es.compare`` for intervals and tests."""
    from .stats._resolve import resolve_metric

    fn, name = resolve_metric(metric)
    import inspect

    if "average" not in inspect.signature(fn).parameters:
        raise InputValidationError(
            f"{name} is a corpus-level metric without per-example scores; use e.g. sentence_bleu, rouge_l, "
            "token_f1 or meteor, or es.compare for corpus metrics."
        )
    if not isinstance(predictions, Mapping) or not predictions:
        raise InputValidationError("predictions must be a dict of system name -> predictions.")
    data, labels = [], []
    for sys_name, preds in predictions.items():
        res = fn(references, preds, average=None, **metric_kwargs)
        vals = np.asarray(res.value, dtype=float)
        if vals.ndim != 1:
            raise InputValidationError(f"{name} does not give one score per example.")
        data.append(vals[~np.isnan(vals)])
        labels.append(str(sys_name))
    ax = _axes(ax, (1.6 + 1.1 * len(labels), 4.2))
    ax.boxplot(
        data, showmeans=True, meanprops={"marker": "D", "markerfacecolor": "#d9822b", "markeredgecolor": "#d9822b"}
    )
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set(ylabel=f"{res.name} per example", title=f"{res.name} by system (diamond = mean)")
    ax.grid(axis="y", alpha=0.3)
    return ax


def critical_difference(result: Any, *, ax: Optional[Axes] = None, title: Optional[str] = None) -> Axes:
    """Critical-difference diagram (Demšar 2006) from :func:`evalsuite.nemenyi_test`: models on an average-rank
    axis (1 = best, on the left), with bars joining groups whose ranks differ by less than the critical
    difference (not significantly different)."""
    models, ranks, cd = list(result.models), np.asarray(result.average_ranks), float(result.critical_difference)
    k = len(models)
    order = np.argsort(ranks)
    ax = _axes(ax, (max(5.0, 1.1 * k), 2.6 + 0.18 * k))
    ax.set_xlim(1, k)
    ax.set_ylim(0, 1)
    ax.spines[["left", "right", "bottom"]].set_visible(False)
    ax.xaxis.set_ticks_position("top")
    ax.set_xticks(range(1, k + 1))
    ax.set_yticks([])
    ax.set_xlabel("Average rank (1 = best)")
    ax.xaxis.set_label_position("top")
    # critical-difference scale bar
    ax.plot([1, 1 + cd], [0.93, 0.93], color="0.2", lw=1.5)
    ax.text(1 + cd + 0.05, 0.93, f"CD = {cd:.2f}", ha="left", va="center", fontsize=8)
    half = (k + 1) // 2
    for pos, idx in enumerate(order):
        r = ranks[idx]
        left = pos < half
        y = 0.75 - 0.6 * (pos if left else k - 1 - pos) / max(1, half)
        x_text = 1 - 0.15 if left else k + 0.15
        ax.plot([r, r, x_text], [0.88, y, y], color="0.3", lw=0.9)
        ax.text(x_text, y, f"{models[idx]} ({r:.2f})", ha="right" if left else "left", va="center", fontsize=9)
    # cliques of models not significantly different
    cliques: list[tuple[float, float]] = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[order[j + 1]] - ranks[order[i]] <= cd:
            j += 1
        if j > i:
            span = (ranks[order[i]], ranks[order[j]])
            if not any(a <= span[0] and span[1] <= b for a, b in cliques):
                cliques.append(span)
    for c, (a, b) in enumerate(cliques):
        yb = 0.86 - 0.05 * (c + 1)
        ax.plot([a - 0.03, b + 0.03], [yb, yb], color="0.1", lw=3)
    if title:
        ax.set_title(title, pad=28)
    return ax


def forest(
    rows: Any,
    *,
    reference: Optional[float] = None,
    ax: Optional[Axes] = None,
    title: Optional[str] = None,
    xlabel: str = "Estimate",
    metric: Optional[str] = None,
) -> Axes:
    """Forest plot: one estimate with its confidence interval per row (subgroups, sites, models).

    ``rows`` is a mapping label → (estimate, low, high), a list of dicts with ``label`` / ``value`` / ``low`` /
    ``high``, or a :class:`~evalsuite.FairnessReport` (``metric=`` picks the per-group measure: ``"tpr"``, the
    default, ``"fpr"``, ``"ppv"``, ``"selection_rate"``, ``"accuracy"`` or ``"roc_auc"``). ``reference`` draws a
    vertical line (e.g. the overall value, or a null of 0 / 1)."""
    items: list[tuple[str, float, float, float]] = []
    if isinstance(rows, Mapping):
        for k, v in rows.items():
            est, lo, hi = (float(x) for x in v)
            items.append((str(k), est, lo, hi))
    elif hasattr(rows, "groups") and isinstance(getattr(rows, "groups", None), (list, tuple)):
        key = metric or "tpr"
        for g in rows.groups:
            if g.get(key) is not None and g.get(f"{key}_low") is not None:
                items.append((str(g["group"]), float(g[key]), float(g[f"{key}_low"]), float(g[f"{key}_high"])))
        xlabel = key.replace("_", " ")
    else:
        for r in rows:
            items.append((str(r["label"]), float(r["value"]), float(r["low"]), float(r["high"])))
    if not items:
        raise InputValidationError("forest() needs at least one row with an estimate and a confidence interval.")
    ax = _axes(ax, (6.0, 0.45 * len(items) + 1.2))
    ys = np.arange(len(items))[::-1]
    for y, (_label, est, lo, hi) in zip(ys, items):
        ax.plot([lo, hi], [y, y], color="0.25", lw=1.4)
        ax.plot([est], [y], marker="s", color="0.1", ms=6)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{lab}  {est:.3g} ({lo:.3g}–{hi:.3g})" for lab, est, lo, hi in items])
    if reference is not None:
        ax.axvline(reference, color="0.5", ls="--", lw=1)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title)
    return ax
