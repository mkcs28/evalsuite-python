"""Find where a model fails: the subgroups (slices) whose performance is clearly worse than everyone else's.

>>> import evalsuite as es
>>> found = es.find_failing_slices(y, pred, features=df[["age", "sex", "site"]])
>>> found.top(5)                 # worst slices with effect sizes, intervals and FDR-adjusted p-values
>>> found.to_html()

Every slice defined by one feature value (numeric features are cut into quantile bins) and, with
``max_order=2``, every pair of values on two features, is scored by the mean per-example loss inside it against
everyone outside it (Welch's t-test). p-values are adjusted for the number of slices examined
(Benjamini–Hochberg by default), so a slice is reported as failing only when the difference is unlikely to be a
fluke of searching many slices. The per-example loss is: 1 − correct for labels, the Brier score or log loss for
probabilities, and the absolute or squared error for numbers; or pass your own ``loss`` per example. This is the
lattice search of SliceLine (Sagadeeva & Boehm, SIGMOD 2021) with a statistical test per slice in place of a
scoring weight.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .core.exceptions import InputValidationError
from .core.options import as_float, as_int
from .core.validation import numeric

__all__ = ["SliceReport", "find_failing_slices", "per_example_loss"]

_LOSSES = ("error", "brier", "log_loss", "absolute", "squared")


def per_example_loss(
    y_true: Any, y_pred: Any = None, *, y_prob: Any = None, loss: Optional[str] = None
) -> np.ndarray:
    """The per-example loss used by :func:`find_failing_slices` (``loss`` picks one of "error", "brier",
    "log_loss", "absolute", "squared"; by default "error" for labels, "brier" for binary probabilities and
    "absolute" for numeric predictions)."""
    y = np.asarray(y_true)
    if y.ndim != 1 or y.size == 0:
        raise InputValidationError("y_true must be a non-empty 1-D array.")
    if loss is not None and loss not in _LOSSES:
        raise InputValidationError(f"loss must be one of {_LOSSES}; got {loss!r}.")
    if y_prob is not None:
        p = numeric(y_prob, "y_prob")
        if p.ndim == 2 and p.shape[1] == 2:
            p = p[:, 1]
        if p.ndim != 1 or p.size != y.size:
            raise InputValidationError("y_prob must hold one probability (of the positive class) per example.")
        if np.any((p < 0) | (p > 1)):
            raise InputValidationError("y_prob must hold probabilities in [0, 1].")
        labels = np.unique(y)
        if labels.size > 2:
            raise InputValidationError("Probability losses need binary y_true; give y_pred for multi-class.")
        if labels.size == 2:
            yb = (y == labels[-1]).astype(float)
        else:
            try:
                yb = (y.astype(float) > 0).astype(float)
            except (TypeError, ValueError):
                raise InputValidationError("With one outcome value, y_true must be 0 / 1.") from None
        pkind = loss or "brier"
        if pkind == "brier":
            return np.asarray((p - yb) ** 2, dtype=float)
        if pkind == "log_loss":
            q = np.clip(p, 1e-15, 1 - 1e-15)
            return np.asarray(-(yb * np.log(q) + (1 - yb) * np.log(1 - q)), dtype=float)
        raise InputValidationError(f"loss {pkind!r} does not apply to probabilities; use 'brier' or 'log_loss'.")
    if y_pred is None:
        raise InputValidationError("Give y_pred or y_prob.")
    pr = np.asarray(y_pred)
    if pr.shape != y.shape:
        raise InputValidationError(f"y_pred has {pr.size} values for {y.size} labels.")
    kind: Optional[str] = loss
    if kind is None:
        is_num = y.dtype.kind in "f" or pr.dtype.kind in "f"
        kind = "absolute" if is_num and np.unique(y).size > 20 else "error"
    if kind == "error":
        return np.asarray(pr != y, dtype=float)
    if kind in ("absolute", "squared"):
        d = numeric(pr, "y_pred") - numeric(y, "y_true")
        return np.asarray(np.abs(d) if kind == "absolute" else d * d, dtype=float)
    raise InputValidationError(f"loss {kind!r} needs y_prob.")


def _columns(features: Any) -> dict[str, np.ndarray]:
    if hasattr(features, "to_dict") and hasattr(features, "columns"):  # pandas / polars
        try:
            return {str(c): np.asarray(features[c].to_numpy()) for c in features.columns}
        except Exception as exc:  # pragma: no cover - unusual frame types
            raise InputValidationError(f"Could not read the feature columns: {exc}") from None
    if isinstance(features, Mapping):
        return {str(k): np.asarray(v) for k, v in features.items()}
    raise InputValidationError("features must be a DataFrame or a mapping of column name to values.")


def _bins(name: str, v: np.ndarray, n_bins: int, max_levels: int) -> list[tuple[str, np.ndarray]]:
    """(description, mask) for every value of a categorical feature or quantile bin of a numeric one."""
    missing = np.array([x is None or (isinstance(x, float) and math.isnan(x)) for x in v.tolist()])
    out: list[tuple[str, np.ndarray]] = []
    numeric_kind = v.dtype.kind in "iuf" and np.unique(v[~missing]).size > max_levels
    if numeric_kind:
        x = v.astype(float)
        edges = np.unique(np.quantile(x[~missing], np.linspace(0, 1, n_bins + 1)))
        for i in range(edges.size - 1):
            lo, hi = edges[i], edges[i + 1]
            last = i == edges.size - 2
            m = (~missing) & (x >= lo) & ((x <= hi) if last else (x < hi))
            out.append((f"{name} in [{lo:.4g}, {hi:.4g}{']' if last else ')'}", m))
    else:
        vals = v[~missing]
        levels, counts = np.unique(vals.astype(str), return_counts=True)
        sv = np.array([str(x) for x in v.tolist()])
        for lev in levels[np.argsort(-counts, kind="stable")][:max_levels]:
            out.append((f"{name} = {lev}", (~missing) & (sv == lev)))
    if missing.any():
        out.append((f"{name} is missing", missing))
    return out


@dataclass(frozen=True)
class SliceReport:
    """Slices ordered by how much worse their loss is than the rest. Each row: ``slice`` (description), ``n``,
    ``loss`` (mean loss inside), ``rest`` (mean loss outside), ``difference``, ``ci_low`` / ``ci_high`` (Welch
    interval of the difference), ``p_value`` and ``p_adjusted``; ``failing`` marks adjusted p < alpha with a
    positive difference."""

    rows: tuple[dict[str, Any], ...]
    loss: str
    overall: float
    n: int
    n_examined: int
    alpha: float
    correction: str

    @property
    def failing(self) -> tuple[dict[str, Any], ...]:
        return tuple(r for r in self.rows if r["failing"])

    def top(self, k: int = 10) -> tuple[dict[str, Any], ...]:
        """The ``k`` slices with the largest loss difference (failing or not)."""
        return self.rows[: int(k)]

    def summary(self, k: int = 10) -> str:
        lines = [
            f"Slice search ({self.loss}; overall {self.overall:.4g}, n={self.n}): {self.n_examined} slices "
            f"examined, {len(self.failing)} clearly worse ({self.correction}-adjusted p < {self.alpha:g})"
        ]
        for r in self.top(k):
            mark = " *" if r["failing"] else ""
            lines.append(
                f"  {r['slice']:<40} n={r['n']:<6} {r['loss']:.4g} vs {r['rest']:.4g}  "
                f"diff {r['difference']:+.4g} [{r['ci_low']:+.4g}, {r['ci_high']:+.4g}]  "
                f"p(adj)={r['p_adjusted']:.3g}{mark}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        return {
            "loss": self.loss,
            "overall": self.overall,
            "n": self.n,
            "n_examined": self.n_examined,
            "alpha": self.alpha,
            "correction": self.correction,
            "rows": [dict(r) for r in self.rows],
        }

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_dataframe(self) -> Any:
        import pandas as pd

        return pd.DataFrame(list(self.rows))

    def to_markdown(self, k: int = 20) -> str:
        head = (
            "| slice | n | loss | rest | difference | CI | p (adj.) | failing |\n|---|---|---|---|---|---|---|---|"
        )
        body = "\n".join(
            f"| {r['slice']} | {r['n']} | {r['loss']:.4g} | {r['rest']:.4g} | {r['difference']:+.4g} | "
            f"[{r['ci_low']:+.4g}, {r['ci_high']:+.4g}] | {r['p_adjusted']:.3g} | "
            f"{'yes' if r['failing'] else ''} |"
            for r in self.top(k)
        )
        return (
            f"{self.n_examined} slices examined ({self.loss}, overall {self.overall:.4g}); "
            f"{len(self.failing)} clearly worse.\n\n{head}\n{body}"
        )

    def to_html(self, k: int = 20) -> str:
        from .html_report import _markdown_tables

        return _markdown_tables(self.to_markdown(k))

    def _repr_html_(self) -> str:
        """Rich display in Jupyter and other notebooks."""
        return str(self.to_html())


def find_failing_slices(
    y_true: Any,
    y_pred: Any = None,
    *,
    features: Any,
    y_prob: Any = None,
    loss: Optional[str] = None,
    losses: Any = None,
    max_order: int = 2,
    n_bins: int = 4,
    max_levels: int = 20,
    min_size: int = 30,
    alpha: float = 0.05,
    correction: str = "bh",
    level: float = 0.95,
) -> SliceReport:
    """Search one- and (``max_order=2``) two-feature slices for clearly worse performance; see the module
    documentation. ``losses`` (one number per example, higher is worse) replaces the built-in losses.
    Slices smaller than ``min_size`` are skipped."""
    alpha = as_float(alpha, "alpha", finite=False)
    level = as_float(level, "level", finite=False)
    n_bins = as_int(n_bins, "n_bins", minimum=1, maximum=1_000_000)
    from . import _stats as stats
    from .stats.effect import adjust_pvalues

    if losses is not None:
        lv = numeric(losses, "losses").ravel()
        kind = "custom loss"
    else:
        lv = per_example_loss(y_true, y_pred, y_prob=y_prob, loss=loss)
        kind = (
            loss
            or ("brier" if y_prob is not None else None)
            or ("error" if np.all(np.isin(lv, (0.0, 1.0))) else "absolute")
        )
    if not np.all(np.isfinite(lv)):
        raise InputValidationError("The per-example losses must be finite.")
    n = lv.size
    cols = _columns(features)
    if not cols:
        raise InputValidationError("Give at least one feature column.")
    for c, v in cols.items():
        if v.shape[0] != n:
            raise InputValidationError(f"Feature {c!r} has {v.shape[0]} values for {n} examples.")
    if max_order not in (1, 2):
        raise InputValidationError("max_order must be 1 or 2.")
    if int(min_size) < 2 or int(n_bins) < 2:
        raise InputValidationError("min_size and n_bins must be at least 2.")
    if not 0 < alpha < 1 or not 0 < level < 1:
        raise InputValidationError("alpha and level must be strictly between 0 and 1.")
    per_feature = {c: _bins(c, v, int(n_bins), int(max_levels)) for c, v in cols.items()}
    candidates: list[tuple[str, np.ndarray]] = [b for bins in per_feature.values() for b in bins]
    if max_order == 2:
        for a, b in itertools.combinations(per_feature, 2):
            for (da, ma), (db, mb) in itertools.product(per_feature[a], per_feature[b]):
                m = ma & mb
                if m.sum() >= min_size:
                    candidates.append((f"{da} & {db}", m))
    total, total2 = float(lv.sum()), float((lv * lv).sum())
    z = float(stats.norm.ppf(0.5 + level / 2))
    rows: list[dict[str, Any]] = []
    for desc, m in candidates:
        k = int(m.sum())
        if k < min_size or n - k < 2:
            continue
        s_in = float(lv[m].sum())
        s2_in = float((lv[m] ** 2).sum())
        mu_in, mu_out = s_in / k, (total - s_in) / (n - k)
        v_in = max(0.0, (s2_in - k * mu_in * mu_in) / (k - 1))
        v_out = max(0.0, ((total2 - s2_in) - (n - k) * mu_out * mu_out) / (n - k - 1))
        se = math.sqrt(v_in / k + v_out / (n - k))
        diff = mu_in - mu_out
        if se == 0:
            p = 1.0 if diff == 0 else 0.0
            df_w = float(n - 2)
        else:
            num = (v_in / k + v_out / (n - k)) ** 2
            den = (v_in / k) ** 2 / (k - 1) + (v_out / (n - k)) ** 2 / (n - k - 1)
            df_w = num / den if den > 0 else float(n - 2)
            p = float(stats.t.sf(diff / se, df_w))  # one-sided: worse inside the slice
        tq = float(stats.t.ppf(0.5 + level / 2, df_w)) if se > 0 else z
        rows.append(
            {
                "slice": desc,
                "n": k,
                "loss": mu_in,
                "rest": mu_out,
                "difference": diff,
                "ci_low": diff - tq * se,
                "ci_high": diff + tq * se,
                "p_value": p,
            }
        )
    if not rows:
        raise InputValidationError(f"No slice has at least {min_size} examples; lower min_size.")
    adj = np.atleast_1d(adjust_pvalues([r["p_value"] for r in rows], method=correction))  # type: ignore[arg-type]
    for r, a in zip(rows, adj):
        r["p_adjusted"] = float(a)
        r["failing"] = bool(a < alpha and r["difference"] > 0)
    rows.sort(key=lambda r: (-r["difference"], r["p_value"]))
    return SliceReport(
        rows=tuple(rows),
        loss=str(kind),
        overall=float(lv.mean()),
        n=n,
        n_examined=len(rows),
        alpha=float(alpha),
        correction=correction,
    )
