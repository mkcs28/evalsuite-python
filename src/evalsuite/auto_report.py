"""One call (or one command) from a table of predictions to a full HTML evaluation report.

>>> import evalsuite as es
>>> es.auto_report("predictions.csv")                 # works out the columns and the task
>>> es.auto_report(df, target="label", prob="risk", groups=["sex"], path="report.html")

From the shell: ``evalsuite report predictions.csv`` writes ``report.html`` next to the data.

Columns are recognised by name (case-insensitive): the outcome (``y_true``, ``label``, ``target``, ``outcome``,
``truth``, ``actual``, ``y``), predicted labels or values (``y_pred``, ``pred``, ``prediction``, ``predicted``),
predicted probabilities (``y_prob``, ``prob``, ``proba``, ``probability``, ``risk``, ``score``, or one
``prob_<class>`` column per class), subgroups (``sex``, ``gender``, ``age_group``, ``race``, ``ethnicity``,
``site``, ``group``) and clusters (``patient_id``, ``subject_id``, ``cluster``). Anything detected wrongly can be
given explicitly. The task follows from the outcome: two classes → binary (discrimination, calibration, TRIPOD+AI
card, fairness when groups exist), more classes → multiclass, otherwise regression.
"""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np

from .core.exceptions import InputValidationError, OptionalDependencyError
from .core.options import as_float, as_list
from .core.validation import labels_of

__all__ = ["auto_report", "AutoReport", "detect_columns"]

_TARGET = ("y_true", "label", "labels", "target", "outcome", "truth", "ground_truth", "actual", "y", "class")
_PRED = ("y_pred", "pred", "prediction", "predicted", "predictions", "yhat", "y_hat")
_PROB = ("y_prob", "prob", "proba", "probability", "risk", "score", "y_score", "p")
_GROUPS = ("sex", "gender", "age_group", "agegroup", "race", "ethnicity", "site", "hospital", "group", "subgroup")
_CLUSTERS = ("patient_id", "subject_id", "patient", "subject", "cluster", "cluster_id")


def _find(cols: Sequence[str], names: Sequence[str]) -> Optional[str]:
    low = {c.lower().strip(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def detect_columns(columns: Sequence[str]) -> dict[str, Any]:
    """Guess which column plays which role (see the module docstring)."""
    cols = [str(c) for c in as_list(columns, "columns")]
    found: dict[str, Any] = {
        "target": _find(cols, _TARGET),
        "pred": _find(cols, _PRED),
        "prob": _find(cols, _PROB),
        "groups": [c for c in cols if c.lower().strip() in _GROUPS],
        "clusters": _find(cols, _CLUSTERS),
    }
    per_class = [c for c in cols if re.fullmatch(r"(?i)(prob|proba|p|y_prob)[_:](.+)", c)]
    if found["prob"] is None and len(per_class) >= 2:
        found["prob"] = per_class
    return found


def detect_models(columns: Sequence[str]) -> dict[str, dict[str, str]]:
    """Model prediction columns for a comparison: ``pred_<model>`` / ``<model>_pred`` (labels or values) and
    ``prob_<model>`` / ``<model>_prob`` (probabilities). Returns ``{"pred": {model: column}, "prob": {...}}``."""
    out: dict[str, dict[str, str]] = {"pred": {}, "prob": {}}
    for c in (str(x) for x in as_list(columns, "columns")):
        for role, words in (("pred", "pred|prediction|yhat"), ("prob", "prob|proba|risk|score")):
            m = re.fullmatch(rf"(?i)(?:{words})[_:\-](.+)", c) or re.fullmatch(rf"(?i)(.+?)[_:\-](?:{words})", c)
            if m and m.group(1).lower() not in ("y", "true", "label", "class"):
                out[role][m.group(1)] = c
                break
    return out


@dataclass(frozen=True)
class AutoReport:
    """The detected set-up, the results that went into the report, and the report's HTML."""

    task: str
    columns: dict[str, Any]
    sections: dict[str, Any] = field(repr=False)
    html: str = field(repr=False)
    path: Optional[str] = None

    def summary(self) -> str:
        c = self.columns
        lines = [f"Auto report: {self.task} task"]
        for role in ("target", "pred", "prob", "groups", "clusters"):
            if c.get(role):
                lines.append(f"  {role:<9} {c[role]}")
        lines.append(f"  Sections: {', '.join(self.sections)}")
        if self.path:
            lines.append(f"  Written to {self.path}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        def conv(v: Any) -> Any:
            if hasattr(v, "to_dict"):
                return v.to_dict()
            if isinstance(v, dict):
                return {str(k): conv(x) for k, x in v.items()}
            return v

        return {
            "task": self.task,
            "columns": dict(self.columns),
            "sections": conv(self.sections),
            "path": self.path,
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        import json

        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_markdown(self) -> str:
        return "```\n" + self.summary() + "\n```"

    def to_html(self) -> str:
        return self.html

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return self.html


def _load(data: Any) -> Any:
    from ._table import Table, read_table

    pd: Any
    try:
        import pandas as pd
    except ImportError:  # EvalSuite's own reader
        pd = None
    if isinstance(data, Table):
        return data
    if isinstance(data, (str, os.PathLike)) and pd is None:
        path = str(data)
        if not os.path.exists(path):
            raise InputValidationError(f"File not found: {path}")
        ext = os.path.splitext(path)[1].lower()
        if ext == ".parquet":
            raise InputValidationError("Reading Parquet files needs pandas (pip install pandas pyarrow).")
        if ext in (".json", ".jsonl"):
            return read_table(path, kind=ext[1:])
        return read_table(path, sep="\t" if ext in (".tsv", ".tab") else ",")
    if isinstance(data, dict) and pd is None:
        return Table({str(k): np.asarray(v) for k, v in data.items()})
    if isinstance(data, (str, os.PathLike)):
        path = str(data)
        if not os.path.exists(path):
            raise InputValidationError(f"File not found: {path}")
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext in (".tsv", ".tab"):
                return pd.read_csv(path, sep="\t")
            if ext == ".parquet":
                return pd.read_parquet(path)
            if ext in (".json", ".jsonl"):
                return pd.read_json(path, lines=ext == ".jsonl")
            return pd.read_csv(path)
        except (ValueError, OSError) as exc:  # pandas' ParserError and EmptyDataError are ValueErrors
            raise InputValidationError(f"Could not read {path} as a table: {exc}") from None
    if hasattr(data, "to_pandas") and not hasattr(data, "iloc"):
        return data.to_pandas()
    if isinstance(data, dict):
        return pd.DataFrame(data)
    if hasattr(data, "iloc"):
        return data
    raise InputValidationError("data must be a file path, a DataFrame or a dict of columns.")


def auto_report(
    data: Any,
    *,
    target: Optional[str] = None,
    pred: Optional[str] = None,
    prob: Union[str, Sequence[str], None] = None,
    groups: Optional[Sequence[str]] = None,
    clusters: Optional[str] = None,
    task: Optional[str] = None,
    threshold: float = 0.5,
    path: Optional[str] = None,
    title: Optional[str] = None,
    random_state: Optional[int] = 0,
    interactive: bool = True,
) -> AutoReport:
    """Detect the columns and task (see the module docstring), evaluate, and build one HTML report. With a file
    path as ``data``, the report is written next to it as ``<name>.report.html`` unless ``path`` is given.
    ``interactive`` (default) adds sortable tables, a row filter, a section menu, metric definitions on hover and
    a light / dark switch (one self-contained file); ``False`` gives the plain static page."""
    threshold = as_float(threshold, "threshold", finite=False)
    import evalsuite as es

    df = _load(data)
    cols = [str(c) for c in df.columns]
    found = detect_columns(cols)
    if target is not None:
        found["target"] = target
    if pred is not None:
        found["pred"] = pred
    if prob is not None:
        found["prob"] = prob
    if groups is not None:
        found["groups"] = list(groups)
    if clusters is not None:
        found["clusters"] = clusters
    t = found["target"]
    if t is None:
        raise InputValidationError(
            f"Could not tell which column is the outcome among {cols[:10]}; pass target= (or --y-true)."
        )
    for role in ("target", "pred", "clusters"):
        if found[role] is not None and found[role] not in cols:
            raise InputValidationError(f"Column {found[role]!r} ({role}) is not in the data.")
    probs = found["prob"]
    prob_cols = [probs] if isinstance(probs, str) else list(probs or [])
    missing = [str(c) for c in prob_cols + labels_of(found["groups"], "groups") if c not in cols]
    if missing:
        raise InputValidationError(f"Columns not in the data: {', '.join(missing)}.")
    if found["pred"] is None and not prob_cols:
        raise InputValidationError("Found no prediction or probability column; pass pred= or prob=.")
    y = df[t].to_numpy()
    keep = ~df[[t] + ([found["pred"]] if found["pred"] else []) + prob_cols].isna().any(axis=1).to_numpy()
    df = df.loc[keep].reset_index(drop=True)
    y = df[t].to_numpy()
    n_classes = len(np.unique(y))
    numeric_target = y.dtype.kind in "iufc"
    if task is None:
        task = "binary" if n_classes == 2 else "regression" if numeric_target and n_classes > 20 else "multiclass"
    yp = df[found["pred"]].to_numpy() if found["pred"] else None
    pp = None
    if prob_cols:
        try:
            pp = (
                df[prob_cols[0]].to_numpy(dtype=float)
                if len(prob_cols) == 1
                else df[prob_cols].to_numpy(dtype=float)
            )
        except (TypeError, ValueError):
            raise InputValidationError(
                f"Probability column(s) {', '.join(prob_cols)} contain text that is not a number; "
                "fix the values or name the columns with prob=."
            ) from None
    cl = df[found["clusters"]].to_numpy() if found["clusters"] else None
    sections: dict[str, Any] = {}
    intro = (
        f"{len(df)} rows of {os.path.basename(str(data)) if isinstance(data, (str, os.PathLike)) else 'data'}"
        f" ({int((~keep).sum())} with missing values dropped). Outcome: {t}; task: {task}."
    )
    if task == "regression":
        if yp is None:
            raise InputValidationError("Regression needs a column of predicted values (pred=).")
        sections["Evaluation"] = es.evaluate(y, yp, clusters=cl, random_state=random_state)
        with contextlib.suppress(ImportError, OptionalDependencyError):  # plots need Matplotlib
            sections["Residuals"] = es.plot.residuals(y, yp)
    else:
        sections["Evaluation"] = es.evaluate(y, yp, y_prob=pp, clusters=cl, random_state=random_state)
        if yp is not None:
            sections["Per-class report"] = es.classification_report(y, yp)
        if task == "binary" and pp is not None and np.ndim(pp) == 1:
            pos = np.unique(y).max()
            yb = (y == pos).astype(int)
            sections["Calibration"] = es.calibration_report(yb, pp, n_resamples=500, random_state=random_state)
            grp = df[found["groups"][0]].to_numpy() if found["groups"] else None
            sections["TRIPOD+AI performance"] = es.report_card(
                yb, pp, threshold=threshold, groups=grp, random_state=random_state
            )
            with contextlib.suppress(ImportError, OptionalDependencyError):  # plots need Matplotlib
                sections["ROC curve"] = es.plot.roc(yb, pp)
                sections["Calibration curve"] = es.plot.calibration(yb, pp)
        if found["groups"] and task == "binary":
            yb = (y == np.unique(y).max()).astype(int)
            pb = (pp >= threshold).astype(int) if pp is not None and np.ndim(pp) == 1 else None
            yhat = pb if pb is not None else (yp == np.unique(y).max()).astype(int)
            gcols = {g: df[g].astype(str).to_numpy() for g in found["groups"]}
            sections["Fairness"] = es.fairness_report(
                yb,
                yhat,
                pp if pp is not None and np.ndim(pp) == 1 else None,
                groups=gcols,
                random_state=random_state,
            )
    page = es.html_report(
        sections,
        title=title or "Evaluation report",
        intro=intro,
        metadata={"Outcome": t, "Task": task},
    )
    if interactive:
        from .html_report import make_interactive

        page = make_interactive(page)
    out = path
    if out is None and isinstance(data, (str, os.PathLike)):
        out = os.path.splitext(str(data))[0] + ".report.html"
    if out is not None and not isinstance(out, (str, os.PathLike)):
        raise InputValidationError(f"path must be a file path (a string); got {type(out).__name__}.")
    if out is not None:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(page)
    try:
        import matplotlib.pyplot as plt

        plt.close("all")
    except ImportError:  # pragma: no cover
        pass
    return AutoReport(task, found, sections, page, out)
