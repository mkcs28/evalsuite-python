"""Differential test of the bridge engine behind the npm, C and Julia packages against the Python package.

The npm (WebAssembly), C and Julia packages compute every metric through ``evalsuite::bridge::call`` in the
``evalsuite`` crate. This builds that engine natively (``cargo build --example bridge_lines``), sends it random
inputs for each bridge metric, computes the same metric in Python, and reports values that differ by more than
1e-12 (relative) and inputs that one side rejects and the other accepts.

    python scripts/bridge_diff.py            # 200 random cases per metric
    python scripts/bridge_diff.py --cases 20
    python scripts/bridge_diff.py --dump cases.tsv   # only write the inputs
"""

# ruff: noqa: S603, S607
from __future__ import annotations

import json
import math
import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evalsuite as es  # noqa: E402

BIN = ROOT / "rust" / "target" / "release" / "examples" / "bridge_lines"
WORDS = ["the", "cat", "sat", "on", "a", "mat", "dog", "ran", "red", "big", "blue", "fast"]


def _labels(rng: np.random.Generator, n: int, k: int = 2) -> list[int]:
    return [int(v) for v in rng.integers(0, k, n)]


def _sentence(rng: np.random.Generator) -> str:
    return " ".join(rng.choice(WORDS, int(rng.integers(1, 12))))


def _cases(rng: np.random.Generator) -> list[tuple[str, dict[str, Any], Callable[[], Any]]]:
    n = int(rng.integers(2, 60))
    y = _labels(rng, n)
    y[0], y[-1] = 0, 1
    yp = [v if rng.random() < 0.75 else 1 - v for v in y]
    prob = [round(float(v), 3) for v in np.clip(np.array(y) * 0.3 + rng.random(n) * 0.7, 0.001, 0.999)]
    w = [round(float(v), 3) + 0.1 for v in rng.random(n)] if rng.random() < 0.3 else None
    yk = _labels(rng, n, 3)
    ypk = [v if rng.random() < 0.6 else int(rng.integers(0, 3)) for v in yk]
    yt = [round(float(v), 4) for v in rng.normal(size=n)]
    yr = [round(a + float(e), 4) for a, e in zip(yt, rng.normal(size=n) * 0.5)]
    out: list[tuple[str, dict[str, Any], Callable[[], Any]]] = []

    def add(metric: str, args: dict[str, Any], py: Callable[[], Any]) -> None:
        out.append((metric, args, py))

    kw = {"sample_weight": w} if w is not None else {}
    for m in ("accuracy", "balanced_accuracy", "mcc"):
        add(m, {"y_true": y, "y_pred": yp, **kw}, lambda m=m: getattr(es, m)(y, yp, **kw))
    for m in ("precision", "recall", "f1"):
        add(m, {"y_true": y, "y_pred": yp, **kw}, lambda m=m: getattr(es, m)(y, yp, **kw))
        for avg in ("macro", "micro", "weighted"):
            add(
                m,
                {"y_true": yk, "y_pred": ypk, "average": avg},
                lambda m=m, avg=avg: getattr(es, m)(yk, ypk, average=avg),
            )
    for m in ("specificity", "sensitivity", "ppv", "npv", "lr_positive", "lr_negative", "youden_j"):
        add(m, {"y_true": y, "y_pred": yp}, lambda m=m: getattr(es, m)(y, yp))
    add("diagnostic_odds_ratio", {"y_true": y, "y_pred": yp}, lambda: es.diagnostic_odds_ratio(y, yp))
    prob_metrics = ("roc_auc", "average_precision", "log_loss", "brier_score")
    for m in (*prob_metrics, "calibration_slope", "calibration_intercept"):
        add(m, {"y_true": y, "y_prob": prob, **kw}, lambda m=m: getattr(es, m)(y, prob, **kw))
    for m in ("expected_calibration_error", "maximum_calibration_error"):
        add(m, {"y_true": y, "y_prob": prob}, lambda m=m: getattr(es, m)(y, prob))
    t = round(float(rng.uniform(0.1, 0.9)), 2)
    add("net_benefit", {"y_true": y, "y_prob": prob, "threshold": t}, lambda: es.net_benefit(y, prob, threshold=t))
    for m in ("mae", "mse", "rmse", "r2", "median_absolute_error", "max_error"):
        add(m, {"y_true": yt, "y_pred": yr}, lambda m=m: getattr(es, m)(yt, yr))
    ytp = [abs(v) + 0.5 for v in yt]
    add("mape", {"y_true": ytp, "y_pred": yr}, lambda: es.mape(ytp, yr))
    refs = [_sentence(rng) for _ in range(int(rng.integers(1, 6)))]
    hyps = [_sentence(rng) for _ in refs]
    add("bleu", {"references": refs, "predictions": hyps}, lambda: es.bleu(refs, hyps))
    add("chrf", {"references": refs, "predictions": hyps}, lambda: es.chrf(refs, hyps))
    add("ter", {"references": refs, "predictions": hyps}, lambda: es.ter(refs, hyps))
    ref_a = [round(float(v), 3) for v in rng.normal(size=200)]
    cur_a = [round(float(v), 3) for v in rng.normal(0.2, 1.1, size=150)]
    add("psi", {"reference": ref_a, "current": cur_a}, lambda: es.population_stability_index(ref_a, cur_a))
    return out


def _value(r: Any) -> Any:
    if isinstance(r, dict):
        return r.get("value", r.get("values"))
    v = getattr(r, "value", r)
    return float(v) if isinstance(v, (int, float, np.floating)) else v


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
        return a.shape == b.shape and all(_close(float(x), float(z)) for x, z in zip(a, b))
    if isinstance(a, str) or isinstance(b, str):
        a = float(a) if a in ("NaN", "Infinity", "-Infinity") else a
        b = float(b) if b in ("NaN", "Infinity", "-Infinity") else b
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b or abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


def main(argv: list[str]) -> int:
    cases_per = int(argv[argv.index("--cases") + 1]) if "--cases" in argv else 200
    if "--dump" in argv:  # only write the inputs (for the WebAssembly comparison in the npm workflow)
        rng = np.random.default_rng(0)
        cases = [c for _ in range(cases_per) for c in _cases(rng)]
        Path(argv[argv.index("--dump") + 1]).write_text("".join(f"{m}\t{json.dumps(a)}\n" for m, a, _ in cases))
        return 0
    subprocess.run(
        ["cargo", "build", "-q", "--release", "-p", "evalsuite", "--example", "bridge_lines"],
        cwd=ROOT / "rust",
        check=True,
    )
    rng = np.random.default_rng(0)
    cases = [c for _ in range(cases_per) for c in _cases(rng)]
    lines = "".join(f"{m}\t{json.dumps(a)}\n" for m, a, _ in cases)
    got = subprocess.run([str(BIN)], input=lines, capture_output=True, text=True, check=True).stdout.splitlines()
    bad = 0
    seen: dict[str, int] = {}
    for (metric, args, py), line in zip(cases, got):
        seen[metric] = seen.get(metric, 0) + 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref: Any = _value(py())
            ref_err = None
        except Exception as e:  # the Python side rejects the input
            ref, ref_err = None, type(e).__name__
        bridge_err = line.startswith("ERR ")
        if bridge_err or ref_err:
            if bridge_err != bool(ref_err):
                bad += 1
                if bad <= 20:
                    shown = ref_err or ref
                    print(f"{metric}: bridge {line[:120]!r} vs Python {shown!r}\n  args {json.dumps(args)[:300]}")
            continue
        val = _value(json.loads(line))
        if not _close(val, ref):
            bad += 1
            if bad <= 20:
                print(f"{metric}: bridge {val!r} vs Python {ref!r}\n  args {json.dumps(args)[:300]}")
    print(f"{len(cases)} cases over {len(seen)} metrics, {bad} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
