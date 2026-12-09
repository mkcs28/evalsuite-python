"""Failure analysis: where and how a model goes wrong.

Five focused views and one report that combines them: the most frequent confusions, the most confident
mistakes, likely label errors, where regression errors concentrate, and the worst group for any metric.

Module notes and examples: docs/modules.md#evalsuitefailure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Union

import numpy as np

from .core.exceptions import InputValidationError
from .core.export import MarkdownHtmlMixin, NanJsonMixin, ReportMixin, file_path, save_as
from .core.frozen import FrozenMapping
from .core.options import as_float, as_int
from .core.validation import numeric, to_numpy

__all__ = [
    "FailureReport",
    "FailureTable",
    "confident_mistakes",
    "error_breakdown",
    "failure_report",
    "likely_label_errors",
    "top_confusions",
    "worst_group",
]


def _cell(v: Any, digits: int) -> str:
    if isinstance(v, (float, np.floating)):
        return "nan" if v != v else f"{float(v):.{digits}f}"
    return str(v)


@dataclass(frozen=True, repr=False)
class FailureTable(NanJsonMixin, MarkdownHtmlMixin, ReportMixin):
    """A small result table (``columns`` × ``rows``) with a title and optional notes."""

    title: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    notes: tuple[str, ...] = ()
    params: FrozenMapping = field(default_factory=FrozenMapping)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return dict(zip(self.columns, self.rows[i]))

    def column(self, name: str) -> list[Any]:
        if name not in self.columns:
            raise InputValidationError(f"No column {name!r}; columns: {', '.join(self.columns)}.")
        j = self.columns.index(name)
        return [r[j] for r in self.rows]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "rows": [dict(zip(self.columns, (_plain(v) for v in r))) for r in self.rows],
            "notes": list(self.notes),
            "params": {k: _plain(v) for k, v in self.params.items()},
        }

    def to_dataframe(self) -> Any:
        import pandas as pd

        return pd.DataFrame(list(self.rows), columns=list(self.columns))

    def to_markdown(self, *, digits: int = 3) -> str:
        lines = [f"### {self.title}", ""]
        if self.rows:
            lines.append("| " + " | ".join(self.columns) + " |")
            lines.append("|" + "---|" * len(self.columns))
            lines += ["| " + " | ".join(_cell(v, digits) for v in r) + " |" for r in self.rows]
        else:
            lines.append("None found.")
        lines += [""] + [f"- {n}" for n in self.notes]
        return "\n".join(lines).rstrip() + "\n"

    def summary(self, *, digits: int = 3) -> str:
        if not self.rows:
            return f"{self.title}: none found." + "".join(f"\n  Note: {n}" for n in self.notes)
        width = [max(len(c), *(len(_cell(r[j], digits)) for r in self.rows)) for j, c in enumerate(self.columns)]
        out = [self.title, "  " + "  ".join(c.ljust(w) for c, w in zip(self.columns, width))]
        out += ["  " + "  ".join(_cell(v, digits).ljust(w) for v, w in zip(r, width)) for r in self.rows]
        out += [f"  Note: {n}" for n in self.notes]
        return "\n".join(out)


def _py(v: Any) -> Any:
    """A NumPy scalar as the plain Python value."""
    return v.item() if isinstance(v, np.generic) else v


def _plain(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and v != v:
        return None
    return v


def _labels(x: Any, name: str) -> np.ndarray:
    a = to_numpy(x, name)
    if a.ndim != 1 or a.shape[0] == 0:
        raise InputValidationError(f"{name} must be a non-empty 1-D sequence of labels.")
    return a


def _probabilities(y_prob: Any, n: int, classes: np.ndarray) -> np.ndarray:
    """``y_prob`` as an n × k matrix over ``classes`` (a 1-D array is P(second class) of a binary problem)."""
    p = numeric(y_prob, "y_prob")
    if p.ndim == 1:
        if classes.shape[0] != 2:
            raise InputValidationError(
                "A 1-D y_prob is the probability of the positive class of a binary problem; for more classes give "
                "one column per class (n × k, columns in sorted label order or as `labels`)."
            )
        p = np.column_stack([1.0 - p, p])
    if p.ndim != 2 or p.shape[0] != n or p.shape[1] != classes.shape[0]:
        raise InputValidationError(
            f"y_prob must be n × k = {n} × {classes.shape[0]} (one column per class); got shape {p.shape}."
        )
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise InputValidationError("y_prob must hold probabilities in [0, 1].")
    return p


def _classes(y: np.ndarray, labels: Optional[Sequence[Any]], k: Optional[int] = None) -> np.ndarray:
    if labels is not None:
        cls = np.asarray(list(labels))
        missing = set(np.unique(y).tolist()) - set(cls.tolist())
        if missing:
            raise InputValidationError(f"labels does not include {sorted(map(str, missing))[:5]} found in y_true.")
        return cls
    cls = np.unique(y)
    if k is not None and cls.shape[0] != k and k > cls.shape[0] and np.issubdtype(cls.dtype, np.integer):
        cls = np.arange(k)  # integer labels 0..k-1 with some classes absent from y_true
    return cls


def top_confusions(
    y_true: Any, y_pred: Any, *, k: int = 10, labels: Optional[Sequence[Any]] = None
) -> FailureTable:
    """The ``k`` most frequent mistakes as (true → predicted) pairs, with their count, the share of that true
    class they take (``rate``) and the share of all mistakes (``share``). Ties keep label order."""
    yt, yp = _labels(y_true, "y_true"), _labels(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise InputValidationError(f"y_true and y_pred differ in length ({yt.shape[0]} and {yp.shape[0]}).")
    k = as_int(k, "k", minimum=1, maximum=1_000_000)
    try:
        cls = _classes(np.concatenate([yt, yp]), labels)
    except TypeError:
        raise InputValidationError(
            "y_true and y_pred must hold comparable labels (all numbers or all strings)."
        ) from None
    ti, pi = np.searchsorted(cls, yt), np.searchsorted(cls, yp)
    if labels is not None:
        index = {v: i for i, v in enumerate(cls.tolist())}
        ti = np.array([index[v] for v in yt.tolist()])
        pi = np.array([index.get(v, -1) for v in yp.tolist()])
        if (pi < 0).any():
            raise InputValidationError("y_pred has labels that are not in `labels`.")
    m = cls.shape[0]
    cm = np.bincount(ti * m + pi, minlength=m * m).reshape(m, m)
    support = cm.sum(axis=1)
    wrong = int(cm.sum() - np.trace(cm))
    off = [(int(cm[i, j]), i, j) for i in range(m) for j in range(m) if i != j and cm[i, j] > 0]
    off.sort(key=lambda t: (-t[0], t[1], t[2]))
    rows = tuple((_py(cls[i]), _py(cls[j]), c, c / support[i], c / wrong) for c, i, j in off[:k])
    notes = []
    if wrong == 0:
        notes.append("No mistakes.")
    elif len(off) > k:
        notes.append(f"{len(off) - k} more confused pairs not shown (k={k}).")
    return FailureTable(
        "Top confusions",
        ("true", "predicted", "count", "rate", "share"),
        rows,
        tuple(notes),
        FrozenMapping({"n": int(yt.shape[0]), "errors": wrong, "error_rate": wrong / yt.shape[0]}),
    )


def confident_mistakes(
    y_true: Any,
    y_prob: Any,
    *,
    k: int = 20,
    labels: Optional[Sequence[Any]] = None,
    min_confidence: float = 0.0,
) -> FailureTable:
    """The ``k`` wrong predictions made with the highest confidence (the predicted class's probability), most
    confident first: often label errors, or the failures that matter most. ``y_prob`` is n × k (one column per
    class, in sorted label order or ``labels``), or for a binary problem the positive-class probability."""
    yt = _labels(y_true, "y_true")
    k = as_int(k, "k", minimum=1, maximum=1_000_000)
    min_confidence = as_float(min_confidence, "min_confidence", low=0.0, high=1.0)
    p0 = numeric(y_prob, "y_prob")
    cls = _classes(yt, labels, p0.shape[1] if p0.ndim == 2 else None)
    p = _probabilities(y_prob, yt.shape[0], cls)
    pred = p.argmax(axis=1)
    conf = p[np.arange(p.shape[0]), pred]
    index = {v: i for i, v in enumerate(cls.tolist())}
    ti = np.array([index[v] for v in yt.tolist()])
    wrong = np.flatnonzero((pred != ti) & (conf >= min_confidence))
    order = wrong[np.lexsort((wrong, -conf[wrong]))][:k]
    rows = tuple((int(i), _py(cls[ti[i]]), _py(cls[pred[i]]), float(conf[i]), float(p[i, ti[i]])) for i in order)
    notes = []
    if wrong.shape[0] > k:
        notes.append(f"{wrong.shape[0] - k} more mistakes not shown (k={k}).")
    return FailureTable(
        "Confident mistakes",
        ("index", "true", "predicted", "confidence", "p_true"),
        rows,
        tuple(notes),
        FrozenMapping({"n": int(yt.shape[0]), "mistakes": int(wrong.shape[0])}),
    )


def likely_label_errors(
    y_true: Any, y_prob: Any, *, labels: Optional[Sequence[Any]] = None, k: Optional[int] = None
) -> FailureTable:
    """Examples whose given label is probably wrong (confident learning; Northcutt, Jiang and Chuang, JAIR
    2021). Each class gets a threshold, the mean probability the model gives that class on examples labelled
    with it; an example is flagged when another class clears its own threshold and has the highest probability
    among the classes that do. Ranked by how much more likely that class is than the given label (``margin``).
    Use out-of-sample (cross-validated) probabilities, or the model will have learned the errors."""
    yt = _labels(y_true, "y_true")
    p0 = numeric(y_prob, "y_prob")
    cls = _classes(yt, labels, p0.shape[1] if p0.ndim == 2 else None)
    p = _probabilities(y_prob, yt.shape[0], cls)
    index = {v: i for i, v in enumerate(cls.tolist())}
    ti = np.array([index[v] for v in yt.tolist()])
    thresholds = np.array(
        [p[ti == c, c].mean() if (ti == c).any() else np.inf for c in range(cls.shape[0])], dtype=np.float64
    )
    above = p >= thresholds[None, :]
    masked = np.where(above, p, -np.inf)
    best = masked.argmax(axis=1)
    has = above.any(axis=1)
    flagged = np.flatnonzero(has & (best != ti))
    margin = p[flagged, best[flagged]] - p[flagged, ti[flagged]]
    order = flagged[np.lexsort((flagged, -margin))]
    if k is not None:
        order = order[: as_int(k, "k", minimum=1, maximum=1_000_000)]
    rows = tuple(
        (int(i), _py(cls[ti[i]]), _py(cls[best[i]]), float(p[i, best[i]]), float(p[i, best[i]] - p[i, ti[i]]))
        for i in order
    )
    return FailureTable(
        "Likely label errors",
        ("index", "given", "suggested", "p_suggested", "margin"),
        rows,
        ("Use out-of-sample (cross-validated) probabilities; review before relabelling.",),
        FrozenMapping(
            {
                "n": int(yt.shape[0]),
                "flagged": int(flagged.shape[0]),
                "thresholds": {str(c): float(t) for c, t in zip(cls.tolist(), thresholds)},
            }
        ),
    )


def error_breakdown(
    y_true: Any, y_pred: Any, *, by: Any = None, bins: int = 5, outlier_z: float = 3.5
) -> FailureTable:
    """Where regression errors concentrate: the examples split into ``bins`` equal-count bins of ``by`` (a
    feature, or ``y_true`` when not given; a categorical ``by`` is grouped by value), each with its size, mean
    absolute error, bias (mean of prediction − truth) and largest absolute error. ``params["outliers"]`` lists
    the examples whose error is extreme (robust z-score above ``outlier_z``, from the median absolute
    deviation)."""
    yt, yp = numeric(y_true, "y_true").ravel(), numeric(y_pred, "y_pred").ravel()
    if yt.shape != yp.shape or yt.shape[0] == 0:
        raise InputValidationError("y_true and y_pred must be non-empty and of the same length.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise InputValidationError("y_true and y_pred must be finite.")
    bins = as_int(bins, "bins", minimum=1, maximum=10_000)
    outlier_z = as_float(outlier_z, "outlier_z", low=0.0, low_open=True)
    err = yp - yt
    n = yt.shape[0]
    key = yt if by is None else to_numpy(by, "by")
    if key.shape[0] != n:
        raise InputValidationError(f"by has {key.shape[0]} values for {n} examples.")
    groups: list[tuple[str, np.ndarray]] = []
    if key.dtype.kind in "biuf":
        kf = key.astype(np.float64)
        order = np.argsort(kf, kind="stable")
        for part in np.array_split(order, min(bins, n)):
            if part.size:
                lo, hi = kf[part].min(), kf[part].max()
                groups.append((f"{lo:.4g} – {hi:.4g}", part))
    else:
        values = sorted(set(key.tolist()), key=str)
        for v in values:
            groups.append((str(v), np.flatnonzero(key == v)))
    rows = tuple(
        (
            name,
            int(idx.size),
            float(np.abs(err[idx]).mean()),
            float(err[idx].mean()),
            float(np.abs(err[idx]).max()),
        )
        for name, idx in groups
    )
    med = np.median(err)
    mad = np.median(np.abs(err - med)) * 1.4826
    z = np.abs(err - med) / mad if mad > 0 else np.zeros(n)
    outliers = np.flatnonzero(z > outlier_z)
    outliers = outliers[np.argsort(-np.abs(err[outliers]), kind="stable")]
    worst = max(rows, key=lambda r: r[2]) if rows else None
    notes = []
    if worst is not None and len(rows) > 1:
        notes.append(
            f"Largest mean absolute error in {'y_true' if by is None else 'by'} = {worst[0]} ({worst[2]:.4g})."
        )
    if outliers.size:
        notes.append(f"{outliers.size} outlying errors (robust z > {outlier_z:g}); see params['outliers'].")
    return FailureTable(
        "Error breakdown",
        ("bin" if key.dtype.kind in "biuf" else "group", "n", "mae", "bias", "max_abs_error"),
        rows,
        tuple(notes),
        FrozenMapping(
            {"n": n, "mae": float(np.abs(err).mean()), "outliers": tuple(int(i) for i in outliers[:100])}
        ),
    )


def worst_group(
    metric: Any,
    y_true: Any,
    y_pred: Any = None,
    *,
    groups: Any,
    y_prob: Any = None,
    min_size: int = 1,
    **kwargs: Any,
) -> FailureTable:
    """Any metric per group, from worst to best, with the gap between the best and the worst group. ``metric``
    is a metric function (``es.recall``) or its name; its direction (higher or lower is better) comes from the
    metric catalogue. Groups smaller than ``min_size`` are skipped; groups where the metric is undefined show
    NaN and are left out of the gap."""
    from .core import registry
    from .stats._resolve import resolve_metric

    fn, name = resolve_metric(metric)
    g = to_numpy(groups, "groups")
    yt = to_numpy(y_true, "y_true")
    n = yt.shape[0]
    if g.ndim != 1 or g.shape[0] != n:
        raise InputValidationError(f"groups must hold one group per example ({n}).")
    min_size = as_int(min_size, "min_size", minimum=1, maximum=1_000_000_000)
    yp = None if y_pred is None else to_numpy(y_pred, "y_pred")
    pr = None if y_prob is None else to_numpy(y_prob, "y_prob")
    for arr, what in ((yp, "y_pred"), (pr, "y_prob")):
        if arr is not None and (arr.ndim == 0 or arr.shape[0] != n):
            raise InputValidationError(f"{what} must hold one entry per example ({n}).")
    higher = True
    for mid in registry.list_metrics():
        if mid.split(".")[-1] == name:
            higher = registry.metric_info(mid).higher_is_better is not False
            break
    import warnings

    rows = []
    for v in sorted(set(g.tolist()), key=str):
        idx = np.flatnonzero(g == v)
        if idx.size < min_size:
            continue
        args: list[Any] = [yt[idx]] + ([yp[idx]] if yp is not None else [])
        extra = dict(kwargs)
        if pr is not None:
            extra["y_prob"] = pr[idx]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = fn(*args, **extra)
            value = float(np.asarray(getattr(res, "value", res), dtype=np.float64))
        except (InputValidationError, ValueError, TypeError):
            value = float("nan")
        rows.append((_py(v), int(idx.size), value))
    defined = [r for r in rows if r[2] == r[2]]
    sign = 1.0 if higher else -1.0  # worst first: the lowest value when higher is better
    rows.sort(key=lambda r: (r[2] != r[2], sign * r[2] if r[2] == r[2] else 0.0, str(r[0])))
    notes, params = [], {"metric": name, "higher_is_better": higher, "groups": len(rows)}
    if len(defined) >= 2:
        ranked = [r for r in rows if r[2] == r[2]]  # rows are already worst first, NaN last
        worst, best = ranked[0], ranked[-1]
        gap = abs(best[2] - worst[2])
        params.update({"worst": _plain(worst[0]), "best": _plain(best[0]), "gap": gap})
        notes.append(
            f"Worst group {worst[0]!r} ({worst[2]:.4g}) vs best {best[0]!r} ({best[2]:.4g}): gap {gap:.4g}."
        )
    if len(defined) < len(rows):
        notes.append(f"{name} is undefined in {len(rows) - len(defined)} group(s) (NaN).")
    return FailureTable(
        f"{name} by group (worst first)", ("group", "n", name), tuple(rows), tuple(notes), FrozenMapping(params)
    )


@dataclass(frozen=True, repr=False)
class FailureReport(NanJsonMixin, MarkdownHtmlMixin, ReportMixin):
    """The failure analyses that apply to the given inputs, as :class:`FailureTable` sections."""

    sections: tuple[FailureTable, ...]
    params: FrozenMapping = field(default_factory=FrozenMapping)

    def __getitem__(self, title: str) -> FailureTable:
        for s in self.sections:
            if s.title == title or s.title.lower().startswith(title.lower()):
                return s
        raise KeyError(f"No section {title!r}; sections: {', '.join(s.title for s in self.sections)}.")

    def summary(self, *, digits: int = 3) -> str:
        head = f"Failure report (n={self.params.get('n')}, task={self.params.get('task')})"
        return "\n\n".join([head] + [s.summary(digits=digits) for s in self.sections])

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": {k: _plain(v) for k, v in self.params.items()},
            "sections": [s.to_dict() for s in self.sections],
        }

    def to_markdown(self, *, digits: int = 3) -> str:
        head = f"## Failure report\n\nn = {self.params.get('n')}, task = {self.params.get('task')}\n\n"
        return head + "\n".join(s.to_markdown(digits=digits) for s in self.sections)

    def save(self, path: Any) -> str:
        """Write the report; the format follows the extension (.json, .md, .html, .txt)."""
        return save_as(
            file_path(path),
            {"json": self.to_json, "markdown": self.to_markdown, "html": self.to_html, "text": self.summary},
        )


def failure_report(
    y_true: Any,
    y_pred: Any = None,
    *,
    y_prob: Any = None,
    groups: Any = None,
    features: Any = None,
    metric: Optional[Union[str, Any]] = None,
    labels: Optional[Sequence[Any]] = None,
    k: int = 10,
) -> FailureReport:
    """Every failure analysis that fits the inputs, in one call.

    Classification (categorical ``y_true``): top confusions (with ``y_pred``), confident mistakes and likely
    label errors (with ``y_prob``), the worst group (with ``groups``; ``metric`` defaults to accuracy) and
    failing slices (with ``features``, via :func:`evalsuite.find_failing_slices`). Regression (numeric
    ``y_true`` and ``y_pred``): the error breakdown by ``y_true`` (and by each group), and the worst group by MAE.
    """
    yt = to_numpy(y_true, "y_true")
    if yt.ndim != 1 or yt.shape[0] == 0:
        raise InputValidationError("y_true must be a non-empty 1-D sequence.")
    if y_pred is None and y_prob is None:
        raise InputValidationError("Give y_pred, y_prob or both.")
    # Regression: real-valued targets (non-integer values, or many distinct ones) predicted by numbers.
    regression = (
        y_pred is not None
        and y_prob is None
        and yt.dtype.kind == "f"
        and to_numpy(y_pred, "y_pred").dtype.kind in "biuf"
        and (not np.all(np.mod(yt, 1) == 0) or np.unique(yt).shape[0] > 20)
    )
    sections: list[FailureTable] = []
    if regression:
        sections.append(error_breakdown(yt, y_pred))
        if groups is not None:
            sections.append(replace(error_breakdown(yt, y_pred, by=groups), title="Error breakdown by group"))
            sections.append(worst_group(metric or "mae", yt, y_pred, groups=groups))
    else:
        if y_pred is not None:
            sections.append(top_confusions(yt, y_pred, k=k, labels=labels))
        if y_prob is not None:
            sections.append(confident_mistakes(yt, y_prob, k=k, labels=labels))
            sections.append(likely_label_errors(yt, y_prob, labels=labels, k=k))
        if groups is not None and y_pred is not None:
            sections.append(worst_group(metric or "accuracy", yt, y_pred, groups=groups))
    if features is not None:
        from .slices import find_failing_slices

        prob = y_prob if y_prob is None or numeric(y_prob, "y_prob").ndim == 1 else None  # multiclass: 0/1 loss
        sr = find_failing_slices(yt, y_pred, features=features, y_prob=prob if y_pred is None else None)
        rows = tuple(
            (r["slice"], int(r["n"]), float(r["loss"]), float(r["rest"]), float(r["p_adjusted"]))
            for r in sr.failing[:k]
        )
        sections.append(
            FailureTable(
                f"Failing slices ({sr.loss})",
                ("slice", "n", "loss", "rest", "p_adjusted"),
                rows,
                () if rows else ("No slice is significantly worse than the rest.",),
                FrozenMapping({"examined": int(sr.n_examined), "failing": len(sr.failing)}),
            )
        )
    return FailureReport(
        tuple(sections),
        FrozenMapping({"n": int(yt.shape[0]), "task": "regression" if regression else "classification"}),
    )
