"""Inference efficiency and operational cost (v0.5.0): time to first token, time per output token, end-to-end
latency and its percentiles, throughput, token counts, cost, resource utilisation, energy, request rate and
availability. Inputs are the timestamps, counts and readings your serving stack or load test records; times are
in seconds unless stated.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

from ..core.exceptions import InputValidationError
from ..core.options import as_float
from ..core.registry import metric
from ..core.result import MetricResult
from ._common import floats, rate, same_length, seq, summary

__all__ = [
    "availability",
    "energy_per_request",
    "inference_cost",
    "latency_percentiles",
    "requests_per_second",
    "resource_utilization",
    "throughput",
    "time_per_output_token",
    "time_to_first_token",
    "token_usage",
]

_C = "efficiency"


def _durations(start: Any, end: Any, a: str, b: str) -> np.ndarray:
    s, e = floats(start, a), floats(end, b)
    same_length((a, s), (b, e))
    d = e - s
    if np.any(d < 0):
        raise InputValidationError(f"{b} must not be earlier than {a}.")
    return np.asarray(d, dtype=np.float64)


def _stat_result(
    metric: str, name: str, x: np.ndarray, unit: str, extra: Optional[dict[str, Any]] = None
) -> MetricResult:
    return MetricResult(metric, name, float(x.mean()), {"unit": unit, **summary(x), **(extra or {})})


@metric("efficiency")
def time_to_first_token(request_times: Any, first_token_times: Any) -> MetricResult:
    return _stat_result(
        "time_to_first_token",
        "Time to first token",
        _durations(request_times, first_token_times, "request_times", "first_token_times"),
        "s",
    )


@metric("efficiency")
def time_per_output_token(first_token_times: Any, end_times: Any, output_tokens: Any) -> MetricResult:
    d = _durations(first_token_times, end_times, "first_token_times", "end_times")
    n = floats(output_tokens, "output_tokens", lo=0)
    same_length(("end_times", d), ("output_tokens", n))
    keep = n > 1
    if not keep.any():
        raise InputValidationError("TPOT needs requests with at least two output tokens.")
    return _stat_result(
        "time_per_output_token", "Time per output token", d[keep] / (n[keep] - 1), "s", {"n_used": int(keep.sum())}
    )


@metric("efficiency")
def latency_percentiles(latencies: Any, *, unit: str = "s", percentile: float = 95) -> MetricResult:
    percentile = as_float(percentile, "percentile", finite=False)
    x = floats(latencies, "latencies", lo=0)
    if not 0 <= percentile <= 100:
        raise InputValidationError("percentile must be in [0, 100].")
    s = summary(x, extra=(percentile,))
    value = s[f"p{percentile:g}"]
    return MetricResult("latency_percentiles", f"p{percentile:g} latency", value, {"unit": unit, **s})


@metric("efficiency")
def throughput(output_tokens: Any, start_times: Any, end_times: Any) -> MetricResult:
    n = floats(output_tokens, "output_tokens", lo=0)
    d = _durations(start_times, end_times, "start_times", "end_times")
    same_length(("output_tokens", n), ("end_times", d))
    s, e = floats(start_times, "start_times"), floats(end_times, "end_times")
    span = float(e.max() - s.min())
    if span <= 0:
        raise InputValidationError("The measurement window has zero length.")
    per = n[d > 0] / d[d > 0]
    return MetricResult(
        "throughput",
        "Throughput (tokens/s)",
        float(n.sum() / span),
        {"per_request_tokens_per_second": float(per.mean()) if per.size else float("nan"), "window_s": span},
    )


@metric("efficiency")
def token_usage(input_tokens: Any, output_tokens: Any) -> MetricResult:
    i = floats(input_tokens, "input_tokens", lo=0)
    o = floats(output_tokens, "output_tokens", lo=0)
    same_length(("input_tokens", i), ("output_tokens", o))
    return MetricResult(
        "token_usage",
        "Tokens per request",
        float((i + o).mean()),
        {"input": summary(i), "output": summary(o), "total_input": float(i.sum()), "total_output": float(o.sum())},
    )


@metric("efficiency")
def inference_cost(
    input_tokens: Any,
    output_tokens: Any,
    *,
    input_price: float,
    output_price: float,
    cached_tokens: Any = None,
    cached_price: Optional[float] = None,
) -> MetricResult:
    """Prices are per million tokens. ``cached_tokens`` (part of the input billed at ``cached_price``)."""
    input_price = as_float(input_price, "input_price")
    output_price = as_float(output_price, "output_price")
    if cached_price is not None:
        cached_price = as_float(cached_price, "cached_price")
    i = floats(input_tokens, "input_tokens", lo=0)
    o = floats(output_tokens, "output_tokens", lo=0)
    same_length(("input_tokens", i), ("output_tokens", o))
    if input_price < 0 or output_price < 0:
        raise InputValidationError("Prices must be non-negative.")
    cost = i * input_price / 1e6 + o * output_price / 1e6
    if cached_tokens is not None:
        if cached_price is None or cached_price < 0:
            raise InputValidationError(
                "cached_price (non-negative, per million tokens) is required with cached_tokens."
            )
        c = floats(cached_tokens, "cached_tokens", lo=0)
        same_length(("input_tokens", i), ("cached_tokens", c))
        if np.any(c > i):
            raise InputValidationError("cached_tokens cannot exceed input_tokens.")
        cost = cost - c * (input_price - cached_price) / 1e6
    tokens = float((i + o).sum())
    return MetricResult(
        "inference_cost",
        "Cost per request",
        float(cost.mean()),
        {
            "total_cost": float(cost.sum()),
            "cost_per_1k_tokens": float(cost.sum() / tokens * 1000) if tokens else float("nan"),
        },
    )


@metric("efficiency")
def resource_utilization(readings: Mapping[str, Any]) -> MetricResult:
    """``readings``: mapping series name (``"memory_gb"``, ``"gpu_util"``, ``"cpu_util"``...) -> samples."""
    if not isinstance(readings, Mapping) or not readings:
        raise InputValidationError("readings must map a series name to its samples.")
    out = {}
    for k, v in readings.items():
        x = floats(v, f"readings[{k!r}]", lo=0)
        out[str(k)] = {"peak": float(x.max()), "mean": float(x.mean()), "p95": float(np.percentile(x, 95))}
    key = next((k for k in out if "mem" in k.lower()), next(iter(out)))
    return MetricResult("resource_utilization", f"Peak {key}", out[key]["peak"], {"series": out, "primary": key})


@metric("efficiency")
def energy_per_request(
    power_watts: Any = None,
    *,
    interval_s: Optional[float] = None,
    n_requests: int,
    total_joules: Optional[float] = None,
) -> MetricResult:
    if interval_s is not None:
        interval_s = as_float(interval_s, "interval_s", finite=False)
    if total_joules is not None:
        total_joules = as_float(total_joules, "total_joules", finite=False)
    if isinstance(n_requests, bool) or not isinstance(n_requests, (int, np.integer)) or n_requests < 1:
        raise InputValidationError("n_requests must be a positive integer.")
    if total_joules is not None:
        if total_joules < 0:
            raise InputValidationError("total_joules must be non-negative.")
        joules = float(total_joules)
    else:
        if power_watts is None or interval_s is None or interval_s <= 0:
            raise InputValidationError("Pass power_watts with a positive interval_s, or total_joules.")
        p = floats(power_watts, "power_watts", lo=0)
        joules = float(np.sum((p[1:] + p[:-1]) / 2) * interval_s) if p.size > 1 else float(p[0] * interval_s)
    wh = joules / 3600
    return MetricResult(
        "energy_per_request",
        "Energy per request (Wh)",
        wh / n_requests,
        {"total_wh": wh, "joules_per_request": joules / n_requests},
    )


@metric("efficiency")
def requests_per_second(completion_times: Any, *, start_time: Optional[float] = None) -> MetricResult:
    """With ``start_time`` (when the load test began) the rate is n / (t_last − start_time)."""
    if start_time is not None:
        start_time = as_float(start_time, "start_time", finite=False)
    t = np.sort(floats(completion_times, "completion_times"))
    if start_time is not None:
        span, n = float(t[-1] - start_time), t.size
    else:
        if t.size < 2:
            raise InputValidationError("Need at least two completions (or pass start_time).")
        span, n = float(t[-1] - t[0]), t.size - 1
    if span <= 0:
        raise InputValidationError("The measurement window has zero length.")
    return MetricResult(
        "requests_per_second", "Requests per second", n / span, {"window_s": span, "completed": int(t.size)}
    )


@metric("efficiency")
def availability(success: Any, *, slo: float = 0.999) -> MetricResult:
    slo = as_float(slo, "slo", finite=False)
    items = seq(success, "success")
    ok = np.array(
        [
            s is True or s == 1 or (isinstance(s, (int, np.integer)) and 200 <= int(s) < 400) or s == "ok"
            for s in items
        ]
    )
    if not 0 < slo < 1:
        raise InputValidationError("slo must be in (0, 1).")
    r = rate("availability", "Availability", ok)
    err = 1 - float(ok.mean())
    return MetricResult(
        r.metric,
        r.name,
        r.value,
        {**r.params, "error_rate": err, "slo": slo, "error_budget_remaining": 1 - err / (1 - slo)},
    )
