"""Paper tables: models × metrics with confidence intervals, the best value per metric in bold and a mark on
models that differ significantly from a baseline. Exports to LaTeX (booktabs), Markdown, HTML and CSV.

Module notes and examples: docs/modules.md#evalsuitepaper.
"""

from __future__ import annotations

import html as _html
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from .core.exceptions import InputValidationError
from .core.export import ReportMixin, csv_text, write_text
from .core.result import _latex_escape

__all__ = ["PaperTable", "paper_table"]


def _cell(v: Any, where: str) -> tuple[float, Optional[float], Optional[float]]:
    """(estimate, low, high) from a number, a (est, low, high) triple, a ConfidenceInterval or a MetricResult."""
    if hasattr(v, "estimate") and hasattr(v, "low") and hasattr(v, "high"):
        est, lo, hi = v.estimate, v.low, v.high
    elif hasattr(v, "value") and hasattr(v, "name"):
        est, lo, hi = float(v), None, None
    elif isinstance(v, (tuple, list)) and len(v) == 3:
        est, lo, hi = v
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        est, lo, hi = v, None, None
    else:
        raise InputValidationError(
            f"{where}: expected a number, an (estimate, low, high) triple or a confidence interval; got {v!r}."
        )
    try:
        out = (float(est), None if lo is None else float(lo), None if hi is None else float(hi))
    except (TypeError, ValueError):
        raise InputValidationError(f"{where}: values must be numbers; got {v!r}.") from None
    return out


@dataclass(frozen=True, repr=False)
class PaperTable(ReportMixin):
    """A models × metrics table ready for a paper. ``cells[model][metric]`` is (estimate, low, high, p)."""

    models: tuple[str, ...]
    metrics: tuple[str, ...]
    cells: Mapping[str, Mapping[str, tuple[float, Optional[float], Optional[float], Optional[float]]]]
    higher_is_better: Mapping[str, bool]
    baseline: Optional[str] = None
    alpha: float = 0.05
    params: dict[str, Any] = field(default_factory=dict)

    def _best(self, metric: str) -> Optional[float]:
        vals = [self.cells[m][metric][0] for m in self.models if metric in self.cells[m]]
        vals = [v for v in vals if not math.isnan(v)]
        if not vals:
            return None
        return max(vals) if self.higher_is_better[metric] else min(vals)

    def _rows(self, digits: int) -> list[list[tuple[str, bool, bool]]]:
        """Per row: (text, is_best, is_significant) for each metric."""
        best = {k: self._best(k) for k in self.metrics}
        out = []
        for m in self.models:
            row = []
            for k in self.metrics:
                if k not in self.cells[m]:
                    row.append(("–", False, False))
                    continue
                est, lo, hi, p = self.cells[m][k]
                txt = f"{est:.{digits}f}"
                if lo is not None and hi is not None:
                    txt += f" [{lo:.{digits}f}, {hi:.{digits}f}]"
                row.append((txt, best[k] is not None and est == best[k], p is not None and p < self.alpha))
            out.append(row)
        return out

    def _note(self) -> str:
        parts = ["Best value per metric in bold."]
        if any(c[3] is not None for r in self.cells.values() for c in r.values()):
            ref = f"the baseline ({self.baseline})" if self.baseline else "the baseline"
            parts.append(f"* differs significantly from {ref} (p < {self.alpha:g}).")
        if any(c[1] is not None for r in self.cells.values() for c in r.values()):
            parts.append("Brackets: confidence interval.")
        return " ".join(parts)

    def to_markdown(self, *, digits: int = 3) -> str:
        lines = ["| Model | " + " | ".join(self.metrics) + " |", "| --- |" + " ---: |" * len(self.metrics)]
        for m, row in zip(self.models, self._rows(digits)):
            cells = [(f"**{t}**" if b else t) + ("\\*" if s else "") for t, b, s in row]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n\n" + self._note()

    def to_latex(self, *, digits: int = 3, caption: Optional[str] = None, label: Optional[str] = None) -> str:
        cols = "l" + "r" * len(self.metrics)
        lines = [r"\begin{table}[ht]", r"\centering"]
        cap = (caption + " " if caption else "") + self._note()
        lines.append(rf"\caption{{{_latex_escape(cap)}}}")
        if label:
            lines.append(rf"\label{{{label}}}")
        lines += [
            rf"\begin{{tabular}}{{{cols}}}",
            r"\toprule",
            "Model & " + " & ".join(_latex_escape(k) for k in self.metrics) + r" \\",
            r"\midrule",
        ]
        for m, row in zip(self.models, self._rows(digits)):
            cells = [(rf"\textbf{{{t}}}" if b else t) + ("$^{*}$" if s else "") for t, b, s in row]
            lines.append(_latex_escape(m) + " & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines)

    def to_html(self, *, digits: int = 3) -> str:
        head = "".join(f"<th>{_html.escape(k)}</th>" for k in self.metrics)
        body = []
        for m, row in zip(self.models, self._rows(digits)):
            tds = "".join(
                f"<td>{'<b>' if b else ''}{_html.escape(t)}{'</b>' if b else ''}{'*' if s else ''}</td>"
                for t, b, s in row
            )
            body.append(f"<tr><th>{_html.escape(m)}</th>{tds}</tr>")
        return (
            f"<table><thead><tr><th>Model</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
            f"<p>{_html.escape(self._note())}</p>"
        )

    def to_csv(self, path: Optional[str] = None) -> str:
        header = ["model"]
        for k in self.metrics:
            header += [k, f"{k}_low", f"{k}_high", f"{k}_p"]
        rows = []
        for m in self.models:
            r: list[Any] = [m]
            for k in self.metrics:
                c = self.cells[m].get(k)
                r += [math.nan] * 4 if c is None else [math.nan if v is None else v for v in c]
            rows.append(r)
        return write_text(csv_text(header, rows), path)

    def summary(self, *, digits: int = 3) -> str:
        return self.to_markdown(digits=digits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": list(self.models),
            "metrics": list(self.metrics),
            "cells": {
                m: {k: dict(zip(("estimate", "low", "high", "p_value"), c)) for k, c in r.items()}
                for m, r in self.cells.items()
            },
            "higher_is_better": dict(self.higher_is_better),
            "baseline": self.baseline,
            "alpha": self.alpha,
        }


def paper_table(
    results: Mapping[str, Mapping[str, Any]],
    *,
    p_values: Optional[Mapping[str, Mapping[str, float]]] = None,
    baseline: Optional[str] = None,
    lower_is_better: Optional[tuple[str, ...]] = (),
    metrics: Optional[tuple[str, ...]] = None,
    alpha: float = 0.05,
) -> PaperTable:
    """Build a models × metrics table. ``results[model][metric]`` is a number, an ``(estimate, low, high)``
    triple, a confidence interval (``es.bootstrap_ci``, ``es.cv_summary``) or a metric result. ``p_values``
    (same shape) marks significant differences from ``baseline`` with an asterisk; take them from
    ``es.compare`` or ``es.cv_compare``. Metrics named in ``lower_is_better`` (errors, losses) bold the
    smallest value. Columns follow ``metrics`` or the order first seen."""
    if not isinstance(results, Mapping) or not results:
        raise InputValidationError("results must be a non-empty mapping of model -> {metric: value}.")
    if not 0 < alpha < 1:
        raise InputValidationError(f"alpha must be in (0, 1); got {alpha}.")
    for arg, nm in ((lower_is_better, "lower_is_better"), (metrics, "metrics")):
        if arg is not None and not (isinstance(arg, (tuple, list)) and all(isinstance(k, str) for k in arg)):
            raise InputValidationError(f"{nm} must be a tuple of metric names; got {arg!r}.")
    lower = tuple(lower_is_better or ())
    if baseline is not None and baseline not in results:
        raise InputValidationError(f"baseline {baseline!r} is not one of the models: {list(results)}.")
    seen: list[str] = []
    cells: dict[str, dict[str, tuple[float, Optional[float], Optional[float], Optional[float]]]] = {}
    pv = p_values or {}
    for model, row in results.items():
        if not isinstance(row, Mapping):
            raise InputValidationError(f"results[{model!r}] must be a mapping of metric -> value.")
        cells[str(model)] = {}
        for k, v in row.items():
            est, lo, hi = _cell(v, f"results[{model!r}][{k!r}]")
            p = pv.get(model, {}).get(k)
            if p is not None and not 0 <= float(p) <= 1:
                raise InputValidationError(f"p_values[{model!r}][{k!r}] must be in [0, 1]; got {p}.")
            cells[str(model)][str(k)] = (est, lo, hi, None if p is None else float(p))
            if str(k) not in seen:
                seen.append(str(k))
    cols = tuple(metrics) if metrics is not None else tuple(seen)
    unknown = set(cols) - set(seen)
    if unknown:
        raise InputValidationError(f"metrics not found in results: {sorted(unknown)}.")
    return PaperTable(
        models=tuple(cells),
        metrics=cols,
        cells=cells,
        higher_is_better={k: k not in lower for k in cols},
        baseline=baseline,
        alpha=alpha,
    )
