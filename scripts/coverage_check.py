"""Check by simulation that EvalSuite's confidence intervals cover the true value about as often as they claim.

    python scripts/coverage_check.py --reps 1000 --json coverage.json

Each case draws data from a model whose true metric value is known, builds a 95% interval ``--reps`` times and
counts how often it contains the truth. A correct method lands near 95%; the script fails (exit 1) when a
method falls below the lower tolerance (binomial noise plus a small allowance for the method's known
small-sample error). Cases: proportion intervals (Wilson, Clopper-Pearson), bootstrap (percentile, BCa) for
accuracy, the DeLong ROC AUC interval, and cross-validation means with and without the Nadeau-Bengio
correction (the uncorrected one is expected to under-cover; it is shown, not checked).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

import evalsuite as es


def _accuracy_data(rng: np.random.Generator, n: int, p: float) -> tuple[np.ndarray, np.ndarray]:
    y = rng.integers(0, 2, n)
    return y, np.where(rng.random(n) < p, y, 1 - y)


def _auc_data(rng: np.random.Generator, n: int, shift: float) -> tuple[np.ndarray, np.ndarray]:
    y = rng.integers(0, 2, n)
    return y, rng.normal(0, 1, n) + shift * y


def _cv_scores(rng: np.random.Generator, n: int, k: int, p: float) -> tuple[np.ndarray, int, int]:
    """k-fold accuracy of a 1-nearest-centroid classifier on Gaussian data; true accuracy is ``p``-calibrated."""
    sep = 2 * _norm_ppf(p)
    y = rng.integers(0, 2, n)
    x = rng.normal(0, 1, n) + sep * y
    folds = np.arange(n) % k
    rng.shuffle(folds)
    scores = []
    for f in range(k):
        tr, te = folds != f, folds == f
        c0, c1 = x[tr & (y == 0)].mean(), x[tr & (y == 1)].mean()
        pred = (np.abs(x[te] - c1) < np.abs(x[te] - c0)).astype(int)
        scores.append(float(np.mean(pred == y[te])))
    n_te = n // k
    return np.array(scores), n - n_te, n_te


def _norm_ppf(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    reps, n = args.reps, args.n
    p_acc, shift = 0.8, 1.0
    auc_true = _norm_cdf(shift / math.sqrt(2))
    cv_true = _norm_cdf(_norm_ppf(p_acc))  # nearest centroid at the midpoint: accuracy Φ(sep/2) = p_acc

    cases: dict[str, tuple[Callable[[np.random.Generator], Any], float, bool]] = {
        "proportion wilson": (
            lambda r: es.proportion_ci(int((r.random(n) < p_acc).sum()), n, method="wilson"),
            p_acc,
            True,
        ),
        "proportion clopper-pearson": (
            lambda r: es.proportion_ci(int((r.random(n) < p_acc).sum()), n, method="clopper-pearson"),
            p_acc,
            True,
        ),
        "bootstrap percentile (accuracy)": (
            lambda r: es.bootstrap_ci(
                es.accuracy,
                *_accuracy_data(r, n, p_acc),
                method="percentile",
                n_resamples=args.resamples,
                random_state=int(r.integers(1 << 31)),
            ),
            p_acc,
            True,
        ),
        "bootstrap bca (accuracy)": (
            lambda r: es.bootstrap_ci(
                es.accuracy,
                *_accuracy_data(r, n, p_acc),
                method="bca",
                n_resamples=args.resamples,
                random_state=int(r.integers(1 << 31)),
            ),
            p_acc,
            True,
        ),
        "delong (roc auc)": (lambda r: es.roc_auc_ci(*_auc_data(r, n, shift)), auc_true, True),
        "cv mean, corrected": (
            lambda r: (lambda s, a, b: es.cv_summary(s, n_train=a, n_test=b))(*_cv_scores(r, n, 10, p_acc)),
            cv_true,
            True,
        ),
        "cv mean, uncorrected": (lambda r: es.cv_summary(_cv_scores(r, n, 10, p_acc)[0]), cv_true, False),
    }
    se = math.sqrt(0.95 * 0.05 / reps)
    floor = 0.95 - 3 * se - 0.015
    rows, ok = [], True
    for name, (make, truth, checked) in cases.items():
        rng = np.random.default_rng(12345)
        hits = 0
        for _ in range(reps):
            ci = make(rng)
            hits += ci.low <= truth <= ci.high
        cov = hits / reps
        good = cov >= floor or not checked
        ok &= good
        flag = "ok" if good else "LOW"
        if not checked:
            flag = "shown only (expected to under-cover)"
        print(f"{name:34s} coverage {cov:.3f}  {flag}")
        rows.append({"case": name, "coverage": cov, "checked": checked, "ok": good})
    print(f"nominal 0.95, failing below {floor:.3f} ({reps} repetitions, n = {n}); evalsuite {es.__version__}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"reps": reps, "n": n, "floor": floor, "rows": rows}, fh, indent=1)
    return 0 if ok else 1


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


if __name__ == "__main__":
    sys.exit(main())
