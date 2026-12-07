"""Model tests: assert that a metric clears a bar, optionally by its confidence interval.

>>> import evalsuite as es
>>> result = es.evaluate(y, pred, y_prob=prob)
>>> es.assert_metric(result, "roc_auc", ">=", 0.80)                    # the estimate
>>> es.assert_metric(result, "roc_auc", ">=", 0.80, using="ci_low")    # the whole interval clears the bar
>>> es.assert_no_regression(result, model="v3")                        # against the recorded history

With pytest, the ``assert_metric`` fixture is the same function (the plugin loads automatically when EvalSuite
is installed), and failures show the value, interval and bar:

    def test_model_quality(assert_metric):
        assert_metric(es.evaluate(y, pred, y_prob=prob), "roc_auc", ">=", 0.80, using="ci_low")
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Any, Optional

from .core.options import as_float

__all__ = ["assert_metric", "assert_no_regression", "MetricAssertionError"]

_OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
    "==": operator.eq,
}


class MetricAssertionError(AssertionError):
    """A metric did not clear its bar."""


def _lookup(result: Any, metric: str) -> tuple[float, Optional[float], Optional[float]]:
    from .workflow import metrics_dict

    flat = metrics_dict(result)
    if metric not in flat:
        close = [k for k in flat if not k.endswith(("_ci_low", "_ci_high"))]
        raise MetricAssertionError(f"No metric {metric!r} in this result; it has: {', '.join(close)}.")
    return flat[metric], flat.get(f"{metric}_ci_low"), flat.get(f"{metric}_ci_high")


def assert_metric(
    result: Any, metric: str, op: str, bar: float, *, using: str = "value", tolerance: float = 0.0
) -> float:
    """Fail unless ``<metric> <op> bar`` holds for the estimate (``using="value"``) or an interval bound
    (``"ci_low"`` / ``"ci_high"``). ``tolerance`` is allowed slack. Returns the number that was compared."""
    bar = as_float(bar, "bar", finite=False)
    tolerance = as_float(tolerance, "tolerance", finite=False)
    if op not in _OPS:
        raise ValueError(f"op must be one of {', '.join(_OPS)}; got {op!r}.")
    if using not in ("value", "ci_low", "ci_high"):
        raise ValueError("using must be 'value', 'ci_low' or 'ci_high'.")
    value, low, high = _lookup(result, metric)
    x = {"value": value, "ci_low": low, "ci_high": high}[using]
    if x is None:
        raise MetricAssertionError(f"{metric} has no confidence interval; compute the result with ci=True.")
    slack = abs(float(tolerance))
    ok = (
        _OPS[op](x + slack, bar)
        if op in (">=", ">")
        else _OPS[op](x - slack, bar)
        if op in ("<=", "<")
        else (math.isclose(x, bar, abs_tol=slack))
    )
    if not ok:
        ci = f" (interval {low:.4g}–{high:.4g})" if low is not None and high is not None else ""
        what = "estimate" if using == "value" else using.replace("_", " ")
        raise MetricAssertionError(f"{metric}: {what} {x:.4g}{ci} is not {op} {bar:g}.")
    return float(x)


def assert_no_regression(
    result: Any,
    *,
    model: Optional[str] = None,
    dataset: str = "default",
    path: Optional[str] = None,
    tolerance: float = 0.0,
) -> None:
    """Fail when :func:`evalsuite.check_regression` finds a metric that got clearly worse than the latest
    recorded evaluation (passes when there is no history yet)."""
    tolerance = as_float(tolerance, "tolerance", finite=False)
    from .workflow import check_regression

    out = check_regression(result, model=model, dataset=dataset, path=path, tolerance=tolerance)
    if out["regressed"]:
        rows = "; ".join(f"{r['metric']} {r['previous']:.4g} -> {r['current']:.4g}" for r in out["regressed"])
        raise MetricAssertionError(f"Regressed against the recorded baseline: {rows}.")
