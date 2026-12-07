"""Workflow integrations: log results to MLflow or Weights & Biases, keep a history of evaluations and flag
regressions, and serve EvalSuite over HTTP.

>>> import evalsuite as es
>>> es.log_to_mlflow(result)                 # inside an active MLflow run (or pass run_id=)
>>> es.log_to_wandb(result)                  # inside wandb.init()
>>> es.record_history(result, model="v3", dataset="test-2024")   # appends to .evalsuite/history.jsonl
>>> es.check_regression(result, model="v3", dataset="test-2024") # against the latest recorded result
>>> # shell: evalsuite history list | evalsuite serve --port 8000

Logging writes each metric's value and interval bounds as scalar metrics (``accuracy``, ``accuracy_ci_low``,
…), the full result as JSON, and its HTML table, so dashboards show intervals rather than bare numbers. The
history is a plain JSON-lines file (one evaluation per line) that can live in the repository next to the code.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from .core.exceptions import InputValidationError, OptionalDependencyError
from .core.options import as_float

__all__ = [
    "metrics_dict",
    "log_to_mlflow",
    "log_to_wandb",
    "record_history",
    "load_history",
    "check_regression",
    "history_diff",
    "history_html",
    "serve",
]


def metrics_dict(result: Any, *, prefix: str = "") -> dict[str, float]:
    """Flat ``{name: value, name_ci_low: …, name_ci_high: …}`` of an EvalSuite result (evaluation, metric, report
    with ``metrics``); non-finite values are left out."""
    out: dict[str, float] = {}

    def put(name: str, v: Any) -> None:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return
        if math.isfinite(f):
            out[f"{prefix}{name}"] = f

    metrics = getattr(result, "metrics", None)
    if isinstance(metrics, Mapping):
        for key, m in metrics.items():
            if isinstance(m, Mapping):  # report-style {value, low, high}
                put(key, m.get("value"))
                put(f"{key}_ci_low", m.get("low"))
                put(f"{key}_ci_high", m.get("high"))
                continue
            name = getattr(m, "metric", None) or key
            put(name, getattr(m, "value", None))
            params = getattr(m, "params", {}) or {}
            put(f"{name}_ci_low", params.get("ci_low"))
            put(f"{name}_ci_high", params.get("ci_high"))
    elif hasattr(result, "value"):
        name = getattr(result, "metric", None) or "value"
        put(name, result.value)
        params = getattr(result, "params", {}) or {}
        put(f"{name}_ci_low", params.get("ci_low"))
        put(f"{name}_ci_high", params.get("ci_high"))
    if not out:
        raise InputValidationError("No numeric metrics found in this result.")
    return out


def log_to_mlflow(
    result: Any, *, prefix: str = "", run_id: Optional[str] = None, artifact: str = "evalsuite"
) -> dict[str, float]:
    """Log a result to MLflow: scalar metrics (with interval bounds), ``<artifact>.json`` and ``<artifact>.html``.
    Uses the active run, or ``run_id``. Returns the logged metrics."""
    try:
        import mlflow  # type: ignore[import-not-found, unused-ignore]
    except ImportError as exc:
        raise OptionalDependencyError("mlflow", "mlflow", "log_to_mlflow") from exc
    flat = metrics_dict(result, prefix=prefix)
    client_run = mlflow.start_run(run_id=run_id) if run_id else None
    try:
        mlflow.log_metrics(flat)
        if hasattr(result, "to_dict"):
            mlflow.log_dict(result.to_dict(), f"{artifact}.json")
        if hasattr(result, "to_html"):
            mlflow.log_text(str(result.to_html()), f"{artifact}.html")
    finally:
        if client_run is not None:
            mlflow.end_run()
    return flat


def log_to_wandb(result: Any, *, prefix: str = "", table: str = "evalsuite") -> dict[str, float]:
    """Log a result to the active Weights & Biases run: scalar metrics (with interval bounds) and a table of the
    metrics. Returns the logged metrics."""
    try:
        import wandb  # type: ignore[import-not-found, unused-ignore]
    except ImportError as exc:
        raise OptionalDependencyError("wandb", "wandb", "log_to_wandb") from exc
    if getattr(wandb, "run", None) is None:
        raise InputValidationError("No active Weights & Biases run; call wandb.init() first.")
    flat = metrics_dict(result, prefix=prefix)
    rows = [[k, v] for k, v in flat.items()]
    wandb.log({**flat, table: wandb.Table(columns=["metric", "value"], data=rows)})
    return flat


# ----------------------------------------------------------------------------------------------- history


def _history_path(path: Optional[str]) -> str:
    return path or os.environ.get("EVALSUITE_HISTORY") or os.path.join(".evalsuite", "history.jsonl")


def record_history(
    result: Any,
    *,
    model: str,
    dataset: str = "default",
    path: Optional[str] = None,
    note: Optional[str] = None,
) -> dict[str, Any]:
    """Append one evaluation (model version, data set, timestamp, metrics with intervals) to the history file
    (``.evalsuite/history.jsonl`` by default, or ``$EVALSUITE_HISTORY``)."""
    from .version import __version__

    entry = {
        "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "model": str(model),
        "dataset": str(dataset),
        "metrics": metrics_dict(result),
        "evalsuite": __version__,
    }
    if note:
        entry["note"] = note
    p = _history_path(path)
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def load_history(
    *, model: Optional[str] = None, dataset: Optional[str] = None, path: Optional[str] = None
) -> list[dict[str, Any]]:
    """Recorded evaluations, oldest first, optionally for one model and / or data set."""
    p = _history_path(path)
    if not os.path.exists(p):
        return []
    out = []
    with open(p, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                raise InputValidationError(f"{p} line {i + 1} is not valid JSON.") from None
            if (model is None or e.get("model") == model) and (dataset is None or e.get("dataset") == dataset):
                out.append(e)
    return out


def _higher_is_better(name: str) -> bool:
    from .stats.compare import _info

    info = _info(name)
    return True if info is None or info.higher_is_better is None else bool(info.higher_is_better)


def check_regression(
    result: Any,
    *,
    model: Optional[str] = None,
    dataset: str = "default",
    baseline: Optional[Mapping[str, Any]] = None,
    path: Optional[str] = None,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Compare ``result`` with the latest recorded evaluation of ``model`` (any model when None) on ``dataset``,
    or with ``baseline`` (a history entry). A metric regressed when it got worse by more than ``tolerance`` and the
    new confidence interval lies entirely on the worse side of the old estimate. Returns ``{"regressed": [...],
    "improved": [...], "baseline": entry}``."""
    tolerance = as_float(tolerance, "tolerance", finite=False)
    if baseline is None:
        hist = load_history(model=model, dataset=dataset, path=path)
        if not hist:
            return {"regressed": [], "improved": [], "baseline": None}
        baseline = hist[-1]
    old = baseline["metrics"]
    new = metrics_dict(result)
    regressed, improved = [], []
    for name, v in new.items():
        if name.endswith(("_ci_low", "_ci_high")) or name not in old:
            continue
        hib = _higher_is_better(name)
        diff = v - old[name]
        worse = -diff if hib else diff
        lo, hi = new.get(f"{name}_ci_low"), new.get(f"{name}_ci_high")
        clear = (hi is not None and hi < old[name]) if hib else (lo is not None and lo > old[name])
        better_clear = (lo is not None and lo > old[name]) if hib else (hi is not None and hi < old[name])
        row = {"metric": name, "previous": old[name], "current": v, "difference": diff}
        if worse > tolerance and clear:
            regressed.append(row)
        elif better_clear:
            improved.append(row)
    return {"regressed": regressed, "improved": improved, "baseline": baseline}


def history_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> str:
    """A plain-text table of every metric in two history entries: before, after and the change, with ▲ / ▼
    when the change is in the better / worse direction and the new interval excludes the old value."""
    for nm_, e in (("a", a), ("b", b)):
        if not isinstance(e, Mapping) or not isinstance(e.get("metrics"), Mapping):
            raise InputValidationError(
                f"{nm_} must be a history entry (a dict with a 'metrics' dict), as read_history returns."
            )
    ma, mb = a["metrics"], b["metrics"]
    names = [k for k in mb if not k.endswith(("_ci_low", "_ci_high")) and k in ma]
    head = f"{a.get('model', '?')} ({a.get('time', '?')})  →  {b.get('model', '?')} ({b.get('time', '?')})"
    lines = [head, f"  {'metric':<28}{'before':>12}{'after':>12}{'change':>12}"]
    for k in names:
        d = mb[k] - ma[k]
        lo, hi = mb.get(f"{k}_ci_low"), mb.get(f"{k}_ci_high")
        clear = lo is not None and hi is not None and not (lo <= ma[k] <= hi)
        better = (d > 0) == _higher_is_better(k)
        mark = (" ▲" if better else " ▼") if clear and d != 0 else ""
        lines.append(f"  {k:<28}{ma[k]:>12.4g}{mb[k]:>12.4g}{d:>+12.4g}{mark}")
    return "\n".join(lines)


def _sparkline_svg(xs: list[float], lows: list[Optional[float]], highs: list[Optional[float]]) -> str:
    w, h, pad = 220, 48, 4
    vals = [v for v in [*xs, *[x for x in lows if x is not None], *[x for x in highs if x is not None]]]
    lo_v, hi_v = min(vals), max(vals)
    span = (hi_v - lo_v) or 1.0

    def pt(i: int, v: float) -> tuple[float, float]:
        x = pad + (w - 2 * pad) * (i / max(1, len(xs) - 1))
        return x, h - pad - (h - 2 * pad) * (v - lo_v) / span

    band = ""
    if all(x is not None for x in lows) and all(x is not None for x in highs) and len(xs) > 1:
        top = [pt(i, float(v)) for i, v in enumerate(highs)]  # type: ignore[arg-type]
        bot = [pt(i, float(v)) for i, v in enumerate(lows)][::-1]  # type: ignore[arg-type]
        band = '<polygon class="band" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in top + bot) + '"/>'
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, v) for i, v in enumerate(xs)))
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2"/>' for x, y in (pt(i, v) for i, v in enumerate(xs)))
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}">{band}<polyline points="{line}"/>{dots}</svg>'


def history_html(entries: Sequence[Mapping[str, Any]], *, title: str = "Evaluation history") -> str:
    """A self-contained HTML page with one trend line (and interval band) per metric and model, and a table
    of every recorded evaluation."""
    import html as _h

    if isinstance(entries, (str, bytes)) or not all(isinstance(e, Mapping) for e in entries):
        raise InputValidationError("entries must be a list of history entries (dicts), as read_history returns.")
    by_model: dict[str, list[Mapping[str, Any]]] = {}
    for e in entries:
        by_model.setdefault(f"{e.get('model', '?')} · {e.get('dataset', 'default')}", []).append(e)
    cards = []
    for model, es_ in by_model.items():
        metrics = [k for k in es_[-1]["metrics"] if not k.endswith(("_ci_low", "_ci_high"))]
        rows = []
        for k in metrics:
            xs = [float(e["metrics"][k]) for e in es_ if k in e["metrics"]]
            lows = [e["metrics"].get(f"{k}_ci_low") for e in es_ if k in e["metrics"]]
            highs = [e["metrics"].get(f"{k}_ci_high") for e in es_ if k in e["metrics"]]
            if not xs:
                continue
            delta = xs[-1] - xs[0] if len(xs) > 1 else 0.0
            rows.append(
                f"<tr><td>{_h.escape(k)}</td><td class=n>{xs[-1]:.4g}</td><td class=n>{delta:+.4g}</td>"
                f"<td>{_sparkline_svg(xs, lows, highs)}</td></tr>"
            )
        cards.append(
            f"<section><h2>{_h.escape(model)}</h2><p class=meta>{len(es_)} evaluations, "
            f"{_h.escape(str(es_[0].get('time', '')))} → {_h.escape(str(es_[-1].get('time', '')))}</p>"
            "<table><thead><tr><th>Metric</th><th>Latest</th><th>Change since first</th><th>Trend</th></tr>"
            f"</thead><tbody>{''.join(rows)}</tbody></table></section>"
        )
    log = "".join(
        f"<tr><td>{_h.escape(str(e.get('time', '')))}</td><td>{_h.escape(str(e.get('model', '')))}</td>"
        f"<td>{_h.escape(str(e.get('dataset', '')))}</td><td>{_h.escape(str(e.get('note', '') or ''))}</td></tr>"
        for e in reversed(entries)
    )
    style = (
        ":root{--bg:#fff;--fg:#1d1d1f;--muted:#6b6b70;--line:#3b5bdb;--band:rgba(59,91,219,.15);--rule:#e3e3e8}"
        "@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececf0;--muted:#9a9aa2;--line:#8ea2ff;"
        "--band:rgba(142,162,255,.2);--rule:#2b2b31}}"
        "body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;"
        "max-width:960px;padding:24px 16px}h1{font-size:24px}h2{font-size:18px;margin:28px 0 2px}"
        ".meta{color:var(--muted);margin:0 0 8px}table{border-collapse:collapse;width:100%}"
        "th,td{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:left}td.n{text-align:right;"
        "font-variant-numeric:tabular-nums}svg polyline{fill:none;stroke:var(--line);stroke-width:1.6}"
        "svg circle{fill:var(--line)}svg .band{fill:var(--band)}.wrap{overflow-x:auto}"
    )
    body = "".join(cards) or "<p>No evaluations recorded yet.</p>"
    return (
        f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,"
        f"initial-scale=1'><title>{_h.escape(title)}</title><style>{style}</style><h1>{_h.escape(title)}</h1>"
        f"<div class=wrap>{body}</div><h2>All evaluations</h2><div class=wrap><table><thead><tr><th>Time</th>"
        f"<th>Model</th><th>Data set</th><th>Note</th></tr></thead><tbody>{log}</tbody></table></div></html>"
    )


# ----------------------------------------------------------------------------------------------- HTTP service


def serve(
    host: str = "127.0.0.1", port: int = 8000, *, token: Optional[str] = None, timeout: float = 30.0
) -> None:  # pragma: no cover - blocking server loop
    """A small JSON HTTP service (standard library only): ``GET /health``, ``GET /metrics`` (the catalogue) and
    ``POST /evaluate`` with ``{"y_true": [...], "y_pred": [...], "y_prob": [...], ...}`` (any
    :func:`evalsuite.evaluate` keyword) returning the result as JSON. Binds to localhost by default. With
    ``token`` (or ``$EVALSUITE_TOKEN``), ``/evaluate`` requires ``Authorization: Bearer <token>``; ``timeout``
    limits how long a client may take to send its request."""
    timeout = as_float(timeout, "timeout", finite=False)
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    token = token or os.environ.get("EVALSUITE_TOKEN") or None
    if host not in ("127.0.0.1", "localhost", "::1") and token is None:
        print("Warning: listening beyond this computer without a token; anyone who can reach it may use it.")
    server = ThreadingHTTPServer(
        (host, port), _handler_class(BaseHTTPRequestHandler, token=token, timeout=timeout)
    )
    print(f"EvalSuite service on http://{host}:{port} (POST /evaluate, GET /metrics, GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


#: A request may ask for at most this many bootstrap resamples (one request must not occupy the CPU for long).
_MAX_SERVICE_RESAMPLES = 20_000
_MAX_BODY = 50 * 1024 * 1024


def _handler_class(base: Any, *, token: Optional[str] = None, timeout: float = 30.0) -> Any:
    import hmac

    import evalsuite as es

    from .version import __version__

    class Handler(base):  # type: ignore[misc, valid-type, unused-ignore]
        server_version = f"EvalSuite/{__version__}"

        def setup(self) -> None:
            super().setup()
            if timeout and getattr(self, "connection", None) is not None:
                self.connection.settimeout(timeout)

        def _authorised(self) -> bool:
            if token is None:
                return True
            got = str(self.headers.get("Authorization", ""))
            return got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), token.encode())

        def _send(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet by default

        def do_GET(self) -> None:  # noqa: N802 - name required by http.server
            if self.path == "/health":
                self._send(200, {"status": "ok", "version": __version__})
            elif self.path == "/metrics":
                self._send(200, {"metrics": es.list_metrics()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 - name required by http.server
            if self.path != "/evaluate":
                self._send(404, {"error": "not found"})
                return
            if not self._authorised():
                self._send(401, {"error": "missing or wrong bearer token"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = 0
            if n <= 0 or n > _MAX_BODY:
                self._send(413 if n > _MAX_BODY else 400, {"error": "missing or too large request body"})
                return
            try:
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict) or "y_true" not in req:
                    raise InputValidationError("Body must be a JSON object with y_true.")
                allowed = {
                    "y_pred",
                    "y_prob",
                    "task",
                    "metrics",
                    "average",
                    "pos_label",
                    "sample_weight",
                    "clusters",
                    "ci",
                    "level",
                    "n_resamples",
                    "random_state",
                    "baseline_pred",
                    "baseline_prob",
                }
                unknown = set(req) - allowed - {"y_true"}
                if unknown:
                    raise InputValidationError(f"Unknown field(s): {', '.join(sorted(unknown))}.")
                if "n_resamples" in req and not (
                    isinstance(req["n_resamples"], int) and 0 <= req["n_resamples"] <= _MAX_SERVICE_RESAMPLES
                ):
                    raise InputValidationError(
                        f"n_resamples must be a whole number from 0 to {_MAX_SERVICE_RESAMPLES:,} in the service."
                    )
                y_pred = req.pop("y_pred", None)
                result = es.evaluate(req.pop("y_true"), y_pred, **req)
                self._send(200, result.to_dict())
            except (ValueError, TypeError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": f"internal error ({type(exc).__name__})"})  # no internals leaked

    return Handler
