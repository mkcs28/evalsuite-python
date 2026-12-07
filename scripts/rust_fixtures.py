"""Write parity fixtures for the Rust `evalsuite` crate from the Python package.

Each fixture file (rust/evalsuite/tests/fixtures/<group>.json) is a list of cases
``{"fn": name, "args": {...}, "expected": value | {"error": kind}}``; the Rust test
``tests/parity.rs`` replays every case and compares with a relative tolerance.

    python scripts/rust_fixtures.py            # all groups
    python scripts/rust_fixtures.py regression # one group
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import evalsuite as es
from evalsuite.core.exceptions import EvalSuiteError

OUT = Path(__file__).resolve().parents[1] / "rust" / "evalsuite" / "tests" / "fixtures"
GROUPS: dict[str, Callable[[np.random.Generator], list[dict[str, Any]]]] = {}


def group(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        GROUPS[name] = fn
        return fn

    return deco


def plain(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return [plain(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else ("nan" if math.isnan(f) else ("inf" if f > 0 else "-inf"))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def case(fn: str, call: Callable[[], Any], **args: Any) -> dict[str, Any]:
    """Run ``call`` and record its value (``.value`` of a MetricResult) or the error kind."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = call()
            value = out.value if hasattr(out, "value") and hasattr(out, "metric") else out
            expected: Any = plain(value)
        except EvalSuiteError as e:
            expected = {"error": type(e).__name__}
    return {"fn": fn, "args": plain(args), "expected": expected}


# ---- classification ------------------------------------------------------------------------------------
@group("classification")
def classification(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    averages = [None, "micro", "macro", "weighted", "binary"]
    for t in range(40):
        n = int(rng.integers(5, 300))
        k = 2 if t % 3 == 0 else int(rng.integers(3, 6))
        y = rng.integers(0, k, n)
        p = np.where(rng.random(n) < 0.6, y, rng.integers(0, k, n))
        w = (rng.random(n) * 2).round(3) if t % 2 else None
        for avg in averages:
            if avg == "binary" and k != 2:
                continue
            for name in ("precision", "recall", "f1", "specificity", "npv", "jaccard"):
                fn = getattr(es, name)
                out.append(
                    case(
                        name,
                        lambda fn=fn, avg=avg: fn(
                            y, p, average="auto" if avg == "binary" else avg, sample_weight=w
                        ),
                        y_true=y,
                        y_pred=p,
                        average=avg or "none",
                        sample_weight=w,
                    )
                )
            out.append(
                case(
                    "fbeta",
                    lambda avg=avg: es.fbeta(
                        y, p, beta=0.5, average="auto" if avg == "binary" else avg, sample_weight=w
                    ),
                    y_true=y,
                    y_pred=p,
                    beta=0.5,
                    average=avg or "none",
                    sample_weight=w,
                )
            )
        for name in ("accuracy", "hamming_loss", "mcc"):
            fn = getattr(es, name)
            out.append(case(name, lambda fn=fn: fn(y, p, sample_weight=w), y_true=y, y_pred=p, sample_weight=w))
        out.append(
            case(
                "balanced_accuracy",
                lambda: es.balanced_accuracy(y, p, adjusted=bool(t % 2), sample_weight=w),
                y_true=y,
                y_pred=p,
                adjusted=bool(t % 2),
                sample_weight=w,
            )
        )
        for kw in (None, "linear", "quadratic"):
            out.append(
                case(
                    "cohen_kappa",
                    lambda kw=kw: es.cohen_kappa(y, p, weights=kw, sample_weight=w),
                    y_true=y,
                    y_pred=p,
                    weights=kw or "none",
                    sample_weight=w,
                )
            )
        out.append(
            case(
                "confusion_matrix",
                lambda: es.confusion_matrix(y, p, sample_weight=w, normalize="true"),
                y_true=y,
                y_pred=p,
                sample_weight=w,
                normalize="true",
            )
        )
        # probabilities
        if k == 2:
            s = np.round(np.clip(y * 0.3 + rng.random(n) * 0.7, 0, 1), 2)
            for name in ("roc_auc", "average_precision", "log_loss", "brier_score"):
                fn = getattr(es, name)
                out.append(
                    case(
                        "binary." + name,
                        lambda fn=fn: fn(y, s, sample_weight=w),
                        y_true=y,
                        y_prob=s,
                        sample_weight=w,
                    )
                )
            out.append(
                case(
                    "binary.roc_curve",
                    lambda: es.roc_curve(y, s, sample_weight=w),
                    y_true=y,
                    y_prob=s,
                    sample_weight=w,
                )
            )
            out.append(
                case(
                    "binary.pr_curve",
                    lambda: es.pr_curve(y, s, sample_weight=w),
                    y_true=y,
                    y_prob=s,
                    sample_weight=w,
                )
            )
            for strategy in ("uniform", "quantile"):
                out.append(
                    case(
                        "binary.expected_calibration_error",
                        lambda strategy=strategy: es.expected_calibration_error(
                            y, s, n_bins=7, strategy=strategy, sample_weight=w
                        ),
                        y_true=y,
                        y_prob=s,
                        n_bins=7,
                        strategy=strategy,
                        sample_weight=w,
                    )
                )
                out.append(
                    case(
                        "binary.calibration_curve",
                        lambda strategy=strategy: es.calibration_curve(
                            y, s, n_bins=7, strategy=strategy, sample_weight=w
                        ),
                        y_true=y,
                        y_prob=s,
                        n_bins=7,
                        strategy=strategy,
                        sample_weight=w,
                    )
                )
        else:
            P = rng.dirichlet(np.ones(k), n).round(4)
            P = P / P.sum(1, keepdims=True)
            for avg in ("macro", "weighted", None):
                out.append(
                    case(
                        "roc_auc",
                        lambda avg=avg: es.roc_auc(y, P, average=avg, sample_weight=w),
                        y_true=y,
                        y_prob=P,
                        average=avg or "none",
                        multi_class="ovr",
                        sample_weight=w,
                    )
                )
                out.append(
                    case(
                        "average_precision",
                        lambda avg=avg: es.average_precision(y, P, average=avg, sample_weight=w),
                        y_true=y,
                        y_prob=P,
                        average=avg or "none",
                        sample_weight=w,
                    )
                )
            out.append(
                case(
                    "roc_auc",
                    lambda: es.roc_auc(y, P, multi_class="ovo", sample_weight=w),
                    y_true=y,
                    y_prob=P,
                    average="macro",
                    multi_class="ovo",
                    sample_weight=w,
                )
            )
            out.append(
                case(
                    "average_precision",
                    lambda: es.average_precision(y, P, average="micro", sample_weight=w),
                    y_true=y,
                    y_prob=P,
                    average="micro",
                    sample_weight=w,
                )
            )
            for name in ("log_loss", "brier_score"):
                fn = getattr(es, name)
                out.append(
                    case(name, lambda fn=fn: fn(y, P, sample_weight=w), y_true=y, y_prob=P, sample_weight=w)
                )
            out.append(
                case(
                    "top_k_accuracy",
                    lambda: es.top_k_accuracy(y, P, k=2, sample_weight=w),
                    y_true=y,
                    y_prob=P,
                    k=2,
                    sample_weight=w,
                )
            )
    # multilabel
    for t in range(10):
        n, k = int(rng.integers(5, 200)), int(rng.integers(2, 5))
        Y = rng.integers(0, 2, (n, k))
        Pm = np.where(rng.random((n, k)) < 0.7, Y, 1 - Y)
        S = np.round(np.clip(Y * 0.4 + rng.random((n, k)) * 0.6, 0, 1), 2)
        w = rng.random(n).round(3) if t % 2 else None
        for avg in ("micro", "macro", "weighted", "samples", None):
            for name in ("precision", "recall", "f1", "jaccard"):
                fn = getattr(es, name)
                out.append(
                    case(
                        "multilabel." + name,
                        lambda fn=fn, avg=avg: fn(Y, Pm, average=avg, sample_weight=w),
                        y_true=Y,
                        y_pred=Pm,
                        average=avg or "none",
                        sample_weight=w,
                    )
                )
        for name in ("accuracy", "hamming_loss"):
            fn = getattr(es, name)
            out.append(
                case(
                    "multilabel." + name,
                    lambda fn=fn: fn(Y, Pm, sample_weight=w),
                    y_true=Y,
                    y_pred=Pm,
                    sample_weight=w,
                )
            )
        for avg in ("micro", "macro", "weighted", None):
            for name in ("roc_auc", "average_precision"):
                fn = getattr(es, name)
                out.append(
                    case(
                        "multilabel." + name,
                        lambda fn=fn, avg=avg: fn(Y, S, average=avg, sample_weight=w),
                        y_true=Y,
                        y_prob=S,
                        average=avg or "none",
                        sample_weight=w,
                    )
                )
    # string labels and errors
    ys = np.array(["cat", "dog", "cat", "cat", "dog"])
    ps = np.array(["cat", "cat", "cat", "dog", "dog"])
    out.append(
        case("f1", lambda: es.f1(ys, ps, pos_label="dog"), y_true=ys, y_pred=ps, average="binary", pos_label="dog")
    )
    out.append(case("f1", lambda: es.f1(ys, ps), y_true=ys, y_pred=ps, average="binary"))
    out.append(
        case(
            "binary.roc_auc",
            lambda: es.roc_auc([1, 1, 1], [0.2, 0.4, 0.9]),
            y_true=[1, 1, 1],
            y_prob=[0.2, 0.4, 0.9],
        )
    )
    return out


# ---- regression ----------------------------------------------------------------------------------------
@group("regression")
def regression(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    names = [
        "mae",
        "mse",
        "rmse",
        "r2",
        "mape",
        "smape",
        "msle",
        "rmsle",
        "median_absolute_error",
        "explained_variance",
        "mean_bias_error",
        "rae",
        "rse",
    ]
    for t in range(40):
        n = int(rng.integers(2, 400))
        yt = rng.normal(5, 3, n).round(3)
        if t % 4 == 0:
            yt = np.abs(yt)
        yp = (yt + rng.normal(0, 1, n)).round(3)
        if t % 4 == 0:
            yp = np.abs(yp)
        if t % 9 == 0:
            yt[:] = yt[0]
        w = (rng.random(n) * 3).round(3) if t % 2 else None
        for name in names:
            fn = getattr(es, name)
            out.append(
                case(name, lambda fn=fn: fn(yt, yp, sample_weight=w), y_true=yt, y_pred=yp, sample_weight=w)
            )
        out.append(case("max_error", lambda: es.max_error(yt, yp), y_true=yt, y_pred=yp))
        out.append(
            case(
                "adjusted_r2",
                lambda: es.adjusted_r2(yt, yp, n_features=3, sample_weight=w),
                y_true=yt,
                y_pred=yp,
                n_features=3,
                sample_weight=w,
            )
        )
        out.append(
            case(
                "quantile_loss",
                lambda: es.quantile_loss(yt, yp, alpha=0.3, sample_weight=w),
                y_true=yt,
                y_pred=yp,
                alpha=0.3,
                sample_weight=w,
            )
        )
        out.append(
            case(
                "huber_loss",
                lambda: es.huber_loss(yt, yp, delta=1.5, sample_weight=w),
                y_true=yt,
                y_pred=yp,
                delta=1.5,
                sample_weight=w,
            )
        )
    for t in range(8):
        n, k = int(rng.integers(3, 100)), int(rng.integers(2, 4))
        Yt = np.abs(rng.normal(5, 3, (n, k)).round(3))
        Yp = np.abs((Yt + rng.normal(0, 1, (n, k))).round(3))
        for name in ("mae", "rmse", "r2", "msle"):
            fn = getattr(es, name)
            for mo in ("uniform_average", "raw_values", [1.0, 2.0] + [1.0] * (k - 2)):
                out.append(
                    case(
                        "multioutput." + name,
                        lambda fn=fn, mo=mo: fn(Yt, Yp, multioutput=mo),
                        y_true=Yt,
                        y_pred=Yp,
                        multioutput=mo,
                    )
                )
    return out


# ---- clinical, calibration, uncertainty ----------------------------------------------------------------
@group("clinical")
def clinical(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for t in range(40):
        n = int(rng.integers(4, 300))
        y = rng.integers(0, 2, n)
        p = np.where(rng.random(n) < 0.75, y, 1 - y)
        if t % 7 == 0:
            p = y.copy()  # perfect test: infinite / zero ratios
        w = (rng.random(n) * 2).round(3) if t % 2 else None
        for name in ("sensitivity", "ppv", "lr_positive", "lr_negative", "youden_j"):
            fn = getattr(es, name)
            out.append(case(name, lambda fn=fn: fn(y, p, sample_weight=w), y_true=y, y_pred=p, sample_weight=w))
        for corr in (0.0, 0.5):
            out.append(
                case(
                    "diagnostic_odds_ratio",
                    lambda corr=corr: es.diagnostic_odds_ratio(y, p, sample_weight=w, correction=corr),
                    y_true=y,
                    y_pred=p,
                    sample_weight=w,
                    correction=corr,
                )
            )
        r = np.round(np.clip(y * 0.3 + rng.random(n) * 0.7, 0.001, 0.999), 3)
        for thr in (0.1, 0.3, 0.6):
            out.append(
                case(
                    "net_benefit",
                    lambda thr=thr: es.net_benefit(y, r, threshold=thr, sample_weight=w),
                    y_true=y,
                    y_prob=r,
                    threshold=thr,
                    sample_weight=w,
                )
            )
        from evalsuite.clinical.metrics import _binary_risk, net_benefit_curve

        thr = np.array([0.05, 0.2, 0.5, 0.8])
        yy, pp, ww = _binary_risk(y, r, None, w)
        out.append(
            case(
                "decision_curve",
                lambda: np.concatenate(net_benefit_curve(yy, pp, ww, thr)),
                y_true=y,
                y_prob=r,
                thresholds=thr,
                sample_weight=w,
            )
        )
    return out


@group("calibration")
def calibration(rng: np.random.Generator) -> list[dict[str, Any]]:
    from evalsuite import calibration as cal

    out = []
    for t in range(30):
        n = int(rng.integers(12, 400))
        r = np.round(np.clip(rng.beta(2, 3, n), 0.001, 0.999), 3)
        y = (rng.random(n) < r ** (0.7 + t % 3 * 0.3)).astype(int)
        w = (rng.random(n) * 2 + 0.1).round(3) if t % 2 else None
        for strategy in ("uniform", "quantile"):
            out.append(
                case(
                    "maximum_calibration_error",
                    lambda strategy=strategy: cal.maximum_calibration_error(
                        y, r, n_bins=8, strategy=strategy, sample_weight=w
                    ),
                    y_true=y,
                    y_prob=r,
                    n_bins=8,
                    strategy=strategy,
                    sample_weight=w,
                )
            )
        out.append(
            case(
                "calibration_slope",
                lambda: (lambda m: [m.value, m.params["intercept"]])(cal.calibration_slope(y, r, sample_weight=w)),
                y_true=y,
                y_prob=r,
                sample_weight=w,
            )
        )
        out.append(
            case(
                "calibration_intercept",
                lambda: cal.calibration_intercept(y, r, sample_weight=w),
                y_true=y,
                y_prob=r,
                sample_weight=w,
            )
        )
        out.append(
            case(
                "hosmer_lemeshow",
                lambda: (lambda h: [h.statistic, h.p_value])(cal.hosmer_lemeshow(y, r, n_groups=8)),
                y_true=y,
                y_prob=r,
                n_groups=8,
            )
        )
    return out


@group("uncertainty")
def uncertainty(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for t in range(40):
        n = int(rng.integers(3, 300))
        conf = np.round(rng.random(n), int(rng.integers(1, 4)))
        c = rng.random(n) < conf
        if t % 9 == 0:
            c[:] = True
        out.append(
            case(
                "adaptive_calibration_error",
                lambda: es.adaptive_calibration_error(c, conf, n_bins=10),
                correct=c,
                confidence=conf,
                n_bins=10,
            )
        )
        for cov in (0.3, 0.8, 1.0):
            out.append(
                case(
                    "selective_risk",
                    lambda cov=cov: es.selective_risk(c, conf, coverage=cov),
                    correct=c,
                    confidence=conf,
                    coverage=cov,
                )
            )
            out.append(
                case(
                    "risk_at_coverage",
                    lambda cov=cov: es.risk_at_coverage(c, conf, coverage=cov),
                    correct=c,
                    confidence=conf,
                    coverage=cov,
                )
            )
        for risk in (0.0, 0.1, 0.4):
            out.append(
                case(
                    "coverage_at_risk",
                    lambda risk=risk: es.coverage_at_risk(c, conf, risk=risk),
                    correct=c,
                    confidence=conf,
                    risk=risk,
                )
            )
        out.append(
            case(
                "aurc",
                lambda: (lambda m: [m.value, m.params["e_aurc"]])(es.aurc(c, conf)),
                correct=c,
                confidence=conf,
            )
        )
        out.append(
            case(
                "confidence_accuracy_correlation",
                lambda: es.confidence_accuracy_correlation(c, conf),
                correct=c,
                confidence=conf,
            )
        )
        from evalsuite.llmsys.uncertainty import risk_coverage_curve

        out.append(
            case(
                "risk_coverage_curve",
                lambda: np.concatenate(risk_coverage_curve(c, conf)),
                correct=c,
                confidence=conf,
            )
        )
    return out


@group("retrieval")
def retrieval(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for t in range(40):
        nq = int(rng.integers(1, 40))
        retrieved, relevant = [], []
        for _ in range(nq):
            retrieved.append([int(x) for x in rng.permutation(60)[: int(rng.integers(0, 25))]])
            ids = [int(x) for x in rng.choice(60, int(rng.integers(1, 8)), replace=False)]
            relevant.append({i: float(rng.choice([1, 2, 3, 0.5])) for i in ids} if t % 2 else ids)
        rel_json = [
            {str(k): v for k, v in r.items()} if isinstance(r, dict) else {str(k): 1.0 for k in r}
            for r in relevant
        ]
        for k in (1, 5, 10):
            for name in ("precision_at_k", "recall_at_k", "hit_rate_at_k"):
                fn = getattr(es, name)
                out.append(
                    case(
                        name,
                        lambda fn=fn, k=k: fn(relevant, retrieved, k=k, average=None),
                        relevant=rel_json,
                        retrieved=retrieved,
                        k=k,
                    )
                )
        for k in (None, 3, 10):
            out.append(
                case(
                    "mrr",
                    lambda k=k: es.mrr(relevant, retrieved, k=k, average=None),
                    relevant=rel_json,
                    retrieved=retrieved,
                    k=k,
                )
            )
            out.append(
                case(
                    "mean_average_precision_at_k",
                    lambda k=k: es.mean_average_precision_at_k(relevant, retrieved, k=k, average=None),
                    relevant=rel_json,
                    retrieved=retrieved,
                    k=k,
                )
            )
            for gains in ("linear", "exponential"):
                out.append(
                    case(
                        "ndcg_at_k",
                        lambda k=k, gains=gains: es.ndcg_at_k(relevant, retrieved, k=k, gains=gains, average=None),
                        relevant=rel_json,
                        retrieved=retrieved,
                        k=k,
                        gains=gains,
                    )
                )
    return out


@group("stats")
def stats_group(rng: np.random.Generator) -> list[dict[str, Any]]:
    st = es
    out = []
    alts = ("two-sided", "greater", "less")

    def tr(r: Any) -> list[float]:
        v = [r.statistic, r.p_value, r.estimate]
        if r.ci is not None:
            v += [r.ci.low, r.ci.high]
        return v

    for t in range(30):
        n1, n2 = int(rng.integers(2, 60)), int(rng.integers(2, 60))
        a = rng.normal(0, 1, n1).round(int(rng.integers(0, 3)) + 1)
        b = rng.normal(0.3, 1.5, n2).round(int(rng.integers(0, 3)) + 1)
        alt = alts[t % 3]
        for ev in (False, True):
            out.append(
                case(
                    "t_test",
                    lambda ev=ev: tr(st.t_test(a, b, equal_var=ev, alternative=alt)),
                    a=a,
                    b=b,
                    equal_var=ev,
                    alternative=alt,
                )
            )
        out.append(
            case(
                "mann_whitney_test",
                lambda: tr(st.mann_whitney_test(a, b, alternative=alt)),
                a=a,
                b=b,
                alternative=alt,
            )
        )
        m = min(n1, n2)
        out.append(
            case(
                "paired_t_test",
                lambda: tr(st.paired_t_test(a[:m], b[:m], alternative=alt)),
                a=a[:m],
                b=b[:m],
                alternative=alt,
            )
        )
        out.append(
            case(
                "wilcoxon_test",
                lambda: tr(st.wilcoxon_test(a[:m], b[:m], alternative=alt)),
                a=a[:m],
                b=b[:m],
                alternative=alt,
            )
        )
        c = rng.normal(0, 1, n1).round(1)
        out.append(case("kruskal_wallis_test", lambda: tr(st.kruskal_wallis_test(a, b, c)), groups=[a, b, c]))
        g = [rng.normal(i * 0.2, 1, m).round(1) for i in range(int(rng.integers(3, 6)))]
        out.append(case("friedman_test", lambda: tr(st.friedman_test(*g)), groups=g))
        out.append(
            case("shapiro_wilk_test", lambda: (lambda r: [r.statistic, r.p_value])(st.shapiro_wilk_test(a)), x=a)
        )
        for paired in (False, True):
            aa, bb = (a[:m], b[:m]) if paired else (a, b)
            out.append(
                case(
                    "cohens_d",
                    lambda aa=aa, bb=bb, paired=paired: st.cohens_d(aa, bb, paired=paired),
                    a=aa,
                    b=bb,
                    paired=paired,
                )
            )
            out.append(
                case(
                    "hedges_g",
                    lambda aa=aa, bb=bb, paired=paired: st.hedges_g(aa, bb, paired=paired),
                    a=aa,
                    b=bb,
                    paired=paired,
                )
            )
        out.append(case("cliffs_delta", lambda: st.cliffs_delta(a, b), a=a, b=b))
        tab = rng.integers(0, 30, (int(rng.integers(2, 4)), int(rng.integers(2, 4)))) + (t % 2)
        for corr in (True, False):
            out.append(
                case(
                    "chi_square_test",
                    lambda corr=corr: tr(st.chi_square_test(tab, correction=corr)),
                    table=tab,
                    correction=corr,
                )
            )
            out.append(
                case(
                    "cramers_v",
                    lambda corr=corr: st.cramers_v(tab, bias_correction=corr),
                    table=tab,
                    bias_correction=corr,
                )
            )
        t2 = rng.integers(0, 15 if t % 2 else 200, (2, 2))
        out.append(
            case(
                "fisher_exact_test",
                lambda: tr(st.fisher_exact_test(t2, alternative=alt)),
                table=t2,
                alternative=alt,
            )
        )
        pv = rng.random(int(rng.integers(1, 40))).round(3)
        for meth in ("bonferroni", "holm", "hochberg", "bh", "by"):
            out.append(
                case("adjust_pvalues", lambda meth=meth: st.adjust_pvalues(pv, method=meth), p=pv, method=meth)
            )
        k, nn = int(rng.integers(0, 50)), 50
        for meth in ("wilson", "clopper-pearson", "normal"):
            out.append(
                case(
                    "proportion_ci",
                    lambda meth=meth: (lambda r: [r.estimate, r.low, r.high])(
                        st.proportion_ci(k, nn, level=0.9, method=meth)
                    ),
                    successes=k,
                    n=nn,
                    level=0.9,
                    method=meth,
                )
            )
        yt = rng.integers(0, 2, 80)
        pa = np.where(rng.random(80) < 0.7, yt, 1 - yt)
        pb = np.where(rng.random(80) < 0.6, yt, 1 - yt)
        for ex in (None, True, False):
            out.append(
                case(
                    "mcnemar_test",
                    lambda ex=ex: tr(st.mcnemar_test(yt, pa, pb, exact=ex)),
                    y_true=yt,
                    a=pa,
                    b=pb,
                    exact=ex,
                )
            )
        sa = np.round(np.clip(yt * 0.3 + rng.random(80) * 0.7, 0, 1), 2)
        sb = np.round(np.clip(yt * 0.2 + rng.random(80) * 0.8, 0, 1), 2)
        out.append(
            case(
                "roc_auc_ci",
                lambda: (lambda r: [r.estimate, r.low, r.high])(st.roc_auc_ci(yt, sa)),
                y_true=yt,
                y_prob=sa,
            )
        )
        out.append(case("delong_test", lambda: tr(st.delong_test(yt, sa, sb)), y_true=yt, a=sa, b=sb))
        # bootstrap with the compiled core's stream: record the seed Python derives from random_state.
        seed = int(np.random.default_rng(t).integers(0, 2**63))
        for method in ("percentile", "basic", "bca"):
            for metric in ("accuracy", "roc_auc"):
                kw = {"y_pred": pa} if metric == "accuracy" else {"y_prob": sa}
                out.append(
                    case(
                        "bootstrap_ci",
                        lambda method=method, metric=metric, kw=kw: (lambda r: [r.estimate, r.low, r.high])(
                            st.bootstrap_ci(
                                metric,
                                yt,
                                **kw,
                                n_resamples=300,
                                method=method,
                                random_state=t,
                                resampling="native",
                                stratify=bool(t % 2),
                            )
                        ),
                        metric=metric,
                        y_true=yt,
                        pred=pa if metric == "accuracy" else sa,
                        method=method,
                        seed=seed,
                        stratify=bool(t % 2),
                    )
                )
        out.append(
            case(
                "paired_bootstrap_test",
                lambda: tr(
                    st.paired_bootstrap_test(
                        "accuracy",
                        yt,
                        pa,
                        pb,
                        n_resamples=300,
                        random_state=t,
                        resampling="native",
                        stratify=False,
                        alternative=alt,
                    )
                ),
                y_true=yt,
                a=pa,
                b=pb,
                seed=seed,
                alternative=alt,
            )
        )
    return out


def _blob(rng: np.random.Generator, shape: tuple[int, ...], k: int) -> np.ndarray:
    m = np.zeros(shape, dtype=np.int64)
    grid = np.ogrid[tuple(slice(0, s) for s in shape)]
    for c in range(1, k):
        for _ in range(int(rng.integers(0, 3))):
            ctr = [int(rng.integers(0, s)) for s in shape]
            rad = int(rng.integers(1, max(2, min(shape) // 3)))
            m[sum((g - ci) ** 2 for g, ci in zip(grid, ctr)) <= rad * rad] = c
    return m


@group("segmentation")
def segmentation(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for t in range(24):
        shape = (int(rng.integers(5, 40)), int(rng.integers(5, 40))) if t % 3 else (int(rng.integers(4, 14)),) * 3
        k = int(rng.integers(2, 5))
        n_img = int(rng.integers(1, 4))
        yt = [_blob(rng, shape, k) for _ in range(n_img)]
        yp = [np.where(rng.random(shape) < 0.85, m, rng.integers(0, k, shape)) for m in yt]
        ign = 9 if t % 4 == 0 else None
        if ign is not None:
            for m in yt:
                m[rng.random(shape) < 0.05] = ign
        imgs = {
            "y_true": [m.tolist() for m in yt],
            "y_pred": [m.tolist() for m in yp],
            "shape": list(shape),
            "ignore_index": ign,
        }
        for name in ("dice", "iou"):
            fn = getattr(es, name)
            for avg in ("macro", "micro", "weighted", None):
                for agg in ("dataset", "image"):
                    for empty in ("ignore", 1.0):
                        out.append(
                            case(
                                name,
                                lambda fn=fn, avg=avg, agg=agg, empty=empty: fn(
                                    yt,
                                    yp,
                                    num_classes=k,
                                    ignore_index=ign,
                                    average=avg,
                                    aggregate=agg,
                                    empty=empty,
                                ),
                                **imgs,
                                num_classes=k,
                                average=avg or "none",
                                aggregate=agg,
                                empty=empty,
                            )
                        )
        out.append(case("pixel_accuracy", lambda: es.pixel_accuracy(yt, yp, ignore_index=ign), **imgs))
        out.append(
            case(
                "mean_pixel_accuracy",
                lambda: es.mean_pixel_accuracy(yt, yp, num_classes=k, ignore_index=ign),
                **imgs,
                num_classes=k,
            )
        )
        for avg in ("macro", None):
            out.append(
                case(
                    "boundary_iou",
                    lambda avg=avg: es.boundary_iou(
                        yt, yp, num_classes=k, ignore_index=ign, average=avg, dilation_ratio=0.05
                    ),
                    **imgs,
                    num_classes=k,
                    average=avg or "none",
                )
            )
            sp = None if t % 2 else [0.7, 1.3, 1.1][: len(shape)]
            out.append(
                case(
                    "hausdorff_distance",
                    lambda avg=avg, sp=sp: es.hausdorff_distance(
                        yt, yp, num_classes=k, ignore_index=ign, average=avg, spacing=sp
                    ),
                    **imgs,
                    num_classes=k,
                    average=avg or "none",
                    spacing=sp,
                    percentile=100,
                )
            )
            out.append(
                case(
                    "hausdorff_distance",
                    lambda avg=avg, sp=sp: es.hausdorff_distance(
                        yt, yp, num_classes=k, ignore_index=ign, average=avg, spacing=sp, percentile=95
                    ),
                    **imgs,
                    num_classes=k,
                    average=avg or "none",
                    spacing=sp,
                    percentile=95,
                )
            )
            out.append(
                case(
                    "average_surface_distance",
                    lambda avg=avg, sp=sp: es.average_surface_distance(
                        yt, yp, num_classes=k, ignore_index=ign, average=avg, spacing=sp
                    ),
                    **imgs,
                    num_classes=k,
                    average=avg or "none",
                    spacing=sp,
                )
            )
    return out


@group("detection")
def detection(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for t in range(25):
        imgs_t, imgs_p = [], []
        for _ in range(int(rng.integers(1, 8))):
            g = int(rng.integers(0, 8))
            xy = rng.uniform(0, 300, (g, 2))
            wh = rng.uniform(5, 150, (g, 2))
            gb = np.round(np.hstack([xy, xy + wh]), 1)
            gl = rng.integers(0, 3, g)
            crowd = rng.random(g) < 0.1
            keep = rng.random(g) < 0.8
            db = np.round(gb[keep] + rng.normal(0, 6, (int(keep.sum()), 4)), 1)
            db[:, 2:] = np.maximum(db[:, 2:], db[:, :2] + 1)
            extra = int(rng.integers(0, 4))
            exy = rng.uniform(0, 300, (extra, 2))
            db = np.vstack([db, np.round(np.hstack([exy, exy + rng.uniform(5, 80, (extra, 2))]), 1)])
            dl = np.concatenate([gl[keep], rng.integers(0, 3, extra)])
            ds = np.round(rng.random(db.shape[0]), 2)
            imgs_t.append({"boxes": gb.tolist(), "labels": gl.tolist(), "iscrowd": crowd.tolist()})
            imgs_p.append({"boxes": db.tolist(), "labels": dl.tolist(), "scores": ds.tolist()})
        args = {"y_true": imgs_t, "y_pred": imgs_p}
        out.append(
            case(
                "mean_average_precision",
                lambda: es.mean_average_precision(imgs_t, imgs_p),
                **args,
                iou_threshold=None,
            )
        )
        out.append(
            case(
                "mean_average_precision",
                lambda: es.mean_average_precision(imgs_t, imgs_p, iou_threshold=0.5),
                **args,
                iou_threshold=0.5,
            )
        )
        for interp in ("coco", "voc"):
            out.append(
                case(
                    "average_precision_detection",
                    lambda interp=interp: es.average_precision_detection(
                        imgs_t, imgs_p, iou_threshold=0.5, interpolation=interp
                    ),
                    **args,
                    interpolation=interp,
                )
            )
        from evalsuite.vision.detection import detection_report

        out.append(
            case(
                "detection_report", lambda: [v for _, v in detection_report(imgs_t, imgs_p).values.items()], **args
            )
        )
        b1 = np.round(rng.uniform(0, 50, (4, 4)), 1)
        b1[:, 2:] += b1[:, :2]
        b2 = np.round(rng.uniform(0, 50, (3, 4)), 1)
        b2[:, 2:] += b2[:, :2]
        out.append(case("box_iou", lambda: es.box_iou(b1, b2), a=b1, b=b2))
    return out


_WORDS = [
    "the",
    "a",
    "cat",
    "dog",
    "sat",
    "on",
    "mat",
    "quickly",
    ",",
    ".",
    "!",
    "?",
    "it's",
    "3.5",
    "e-mail",
    "don't",
    "New",
    "York",
    "run",
    "running",
    "runs",
    "jumped",
    "&amp;",
    "<skipped>",
    "x-1",
    "1,000",
    "(test)",
    "[ok]",
    '"quote"',
    "éclair",
    "ﬁne",
    "ßtraße",
]


def _sentence(rng: np.random.Generator, lo: int = 0, hi: int = 18) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(int(rng.integers(lo, hi))))


@group("generation")
def generation(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for t in range(30):
        n = int(rng.integers(1, 25))
        preds = [_sentence(rng) for _ in range(n)]
        refs = [[_sentence(rng) for _ in range(int(rng.integers(1, 4)))] for _ in range(n)]
        if t % 3 == 0:
            refs = [[p] + rs[1:] for p, rs in zip(preds, refs)]
        if t % 5 == 0:
            refs = [[r.replace(" ", "\n", 2) for r in rs] for rs in refs]
        a = {"references": refs, "predictions": preds}
        for smooth in ("exp", "floor", "add-k", "none"):
            for lc in (False, True):
                out.append(
                    case(
                        "bleu",
                        lambda smooth=smooth, lc=lc: es.bleu(refs, preds, smooth=smooth, lowercase=lc),
                        **a,
                        smooth=smooth,
                        lowercase=lc,
                        tokenize="13a",
                    )
                )
        out.append(
            case(
                "bleu",
                lambda: es.bleu(refs, preds, tokenize="none"),
                **a,
                smooth="exp",
                lowercase=False,
                tokenize="none",
            )
        )
        out.append(case("sentence_bleu", lambda: es.sentence_bleu(refs, preds, average=None), **a))
        if n >= 2:
            out.append(case("self_bleu", lambda: es.self_bleu(preds), predictions=preds))
        for wo in (0, 2):
            for lc in (False, True):
                out.append(
                    case(
                        "chrf",
                        lambda wo=wo, lc=lc: es.chrf(refs, preds, word_order=wo, lowercase=lc),
                        **a,
                        word_order=wo,
                        lowercase=lc,
                        whitespace=False,
                    )
                )
        out.append(
            case(
                "chrf",
                lambda: es.chrf(refs, preds, whitespace=True, eps_smoothing=True),
                **a,
                word_order=0,
                lowercase=False,
                whitespace=True,
                eps_smoothing=True,
            )
        )
        for cs in (False, True):
            out.append(case("ter", lambda cs=cs: es.ter(refs, preds, case_sensitive=cs), **a, case_sensitive=cs))
        for name in ("rouge_1", "rouge_2", "rouge_l", "rouge_lsum"):
            fn = getattr(es, name)
            for measure in ("fmeasure", "precision", "recall"):
                out.append(
                    case(
                        name,
                        lambda fn=fn, measure=measure: fn(refs, preds, measure=measure, average=None),
                        **a,
                        measure=measure,
                    )
                )
        out.append(case("meteor", lambda: es.meteor(refs, preds, stemmer=None, average=None), **a))
        out.append(
            case(
                "meteor",
                lambda: es.meteor(
                    refs, preds, stemmer=None, alpha=0.7, beta=2.0, gamma=0.3, tokenize="13a", average=None
                ),
                **a,
                alpha=0.7,
                beta=2.0,
                gamma=0.3,
                tokenize="13a",
            )
        )
        for lc in (False, True):
            out.append(
                case("cider", lambda lc=lc: es.cider(refs, preds, lowercase=lc, average=None), **a, lowercase=lc)
            )
        for k in (1, 2, 3):
            out.append(
                case(
                    "distinct_n",
                    lambda k=k: es.distinct_n(preds, n=k, lowercase=bool(t % 2)),
                    predictions=preds,
                    n=k,
                    lowercase=bool(t % 2),
                )
            )
        lp = [(-rng.exponential(1.0, int(rng.integers(1, 30)))).round(4) for _ in range(int(rng.integers(1, 6)))]
        out.append(case("cross_entropy", lambda: es.cross_entropy(lp, base=2), token_logprobs=lp, base=2))
        for avg in ("tokens", "sequences"):
            out.append(
                case("perplexity", lambda avg=avg: es.perplexity(lp, average=avg), token_logprobs=lp, average=avg)
            )
    for line in [
        "Hello, world!",
        "3.5 e-mail x-1 1,000.",
        "&quot;a&quot; &amp; b<skipped>",
        "end-\nline",
        "a.b,c",
        "(ok) [no] {x}",
    ]:
        from evalsuite.text.generation import _tok_13a

        out.append(
            case(
                "tokenize_13a",
                lambda line=line: [len(_tok_13a(line))] + [ord(c) for c in "\x00".join(_tok_13a(line))],
                line=line,
            )
        )
    return out


# ---- agents --------------------------------------------------------------------------------------------
_TOOLS = {
    "search": {
        "type": "object",
        "required": ["q"],
        "properties": {"q": {"type": "string", "minLength": 1}, "k": {"type": "integer", "minimum": 1}},
        "additionalProperties": False,
    },
    "calc": {"type": "object", "properties": {"expr": {"type": "string", "pattern": "^[0-9+*/ -]+$"}}},
    "open": None,
}


def _call(rng: np.random.Generator) -> dict[str, Any]:
    name = ["search", "calc", "open", "delete"][int(rng.integers(0, 4))]
    r = int(rng.integers(0, 6))
    args: Any = [{"q": "x"}, {"q": ""}, {"q": "a", "k": 0}, {"expr": "1+2"}, '{"q": "y", "k": 2}', "{bad json"][r]
    c: dict[str, Any] = {"name": name, "arguments": args}
    o = int(rng.integers(0, 3))
    if o < 2:
        c["ok"] = bool(o)
    return c


@group("agents")
def agents(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for _ in range(60):
        n = int(rng.integers(1, 6))
        trajs = [[_call(rng) for _ in range(int(rng.integers(0, 6)))] for _ in range(n)]
        out.append(
            case(
                "invalid_tool_call_rate", lambda t=trajs: es.invalid_tool_call_rate(t, _TOOLS), trajectories=trajs
            )
        )
        for key in ("schema", "unknown_tool", "execution_failure_rate", "ci_low"):
            out.append(
                case(
                    "invalid_tool_call_rate." + key,
                    lambda t=trajs, key=key: (
                        es.invalid_tool_call_rate(t, _TOOLS).params[key]
                        if key in ("execution_failure_rate", "ci_low")
                        else es.invalid_tool_call_rate(t, _TOOLS).params["by_reason"][key]
                    ),
                    trajectories=trajs,
                )
            )
        out.append(
            case(
                "tool_failure_recovery_rate", lambda t=trajs: es.tool_failure_recovery_rate(t), trajectories=trajs
            )
        )
        ll = int(rng.integers(2, 4))
        out.append(
            case(
                "unnecessary_tool_call_rate",
                lambda t=trajs, ll=ll: es.unnecessary_tool_call_rate(t, loop_length=ll),
                trajectories=trajs,
                loop_length=ll,
            )
        )
        out.append(
            case(
                "unnecessary_tool_call_rate.loop_rate",
                lambda t=trajs, ll=ll: es.unnecessary_tool_call_rate(t, loop_length=ll).params["loop_rate"],
                trajectories=trajs,
                loop_length=ll,
            )
        )
        m = int(rng.integers(1, 12))
        comp = [bool(x) for x in rng.integers(0, 2, m)]
        prog = rng.random(m).round(3).tolist()
        out.append(case("task_completion_rate", lambda c=comp: es.task_completion_rate(c), completed=comp))
        out.append(
            case(
                "task_completion_rate.progress_rate",
                lambda c=comp, p=prog: es.task_completion_rate(c, progress=p).params["progress_rate"],
                completed=comp,
                progress=prog,
            )
        )
        a = rng.integers(0, 5, m).astype(float).tolist()
        o = rng.integers(0, 5, m).astype(float).tolist()
        out.append(
            case("tool_use_efficiency", lambda a=a, o=o: es.tool_use_efficiency(a, o), n_calls=a, optimal_calls=o)
        )
        out.append(
            case(
                "tool_use_efficiency.mean_excess_calls",
                lambda a=a, o=o: es.tool_use_efficiency(a, o).params["mean_excess_calls"],
                n_calls=a,
                optimal_calls=o,
            )
        )
        for key in ("value", "std", "p90", "p99", "mean_steps_completed"):
            out.append(
                case(
                    "steps_per_task." + key,
                    lambda a=a, c=comp, key=key: (
                        lambda r: (
                            r.value
                            if key == "value"
                            else r.params[key]
                            if key == "mean_steps_completed"
                            else r.params["steps"][key]
                        )
                    )(es.steps_per_task(a, completed=c)),
                    steps=a,
                    completed=comp,
                )
            )
        out.append(case("human_intervention_rate", lambda a=a: es.human_intervention_rate(a), interventions=a))
        cost = (rng.random(m) * 3).round(4).tolist()
        for key in ("value", "cost_per_success", "p50"):
            out.append(
                case(
                    "agent_cost_per_task." + key,
                    lambda cst=cost, d=a, c=comp, key=key: (
                        lambda r: (
                            r.value
                            if key == "value"
                            else r.params["time"]["p50"]
                            if key == "p50"
                            else r.params[key]
                        )
                    )(es.agent_cost_per_task(cst, durations=d, completed=c)),
                    costs=cost,
                    durations=a,
                    completed=comp,
                )
            )
        steps = list("abcde")
        plans = [[steps[int(i)] for i in rng.integers(0, 5, int(rng.integers(0, 5)))] for _ in range(m)]
        exe = [[steps[int(i)] for i in rng.integers(0, 5, int(rng.integers(0, 5)))] for _ in range(m)]
        for key in ("value", "precision", "recall", "exact_match"):
            out.append(
                case(
                    "plan_adherence." + key,
                    lambda p=plans, e=exe, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.plan_adherence(p, e)
                    ),
                    plans=plans,
                    executed=exe,
                )
            )
        sl = ["city", "date", "n"]
        st = lambda: {s: [1, 1.0, True, "x", "y"][int(rng.integers(0, 5))] for s in sl if rng.random() < 0.7}
        ex_, pr_ = [st() for _ in range(m)], [st() for _ in range(m)]
        for key in ("value", "slot_accuracy"):
            out.append(
                case(
                    "state_tracking_accuracy." + key,
                    lambda e=ex_, p=pr_, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.state_tracking_accuracy(e, p)
                    ),
                    expected=ex_,
                    predicted=pr_,
                )
            )
    return out


# ---- structured outputs --------------------------------------------------------------------------------
_OUTS = [
    '{"a": 1, "b": [1, 2]}',
    " [1, 2.5] ",
    'Sure! ```json\n{"a": 2}\n``` done',
    'text {"a": {"b": 3}} tail',
    "nope",
    '{"a": "x", "b": [1, 2, 2]}',
    '{"a": 1.0}',
    "```\n[true, null]\n```",
    "{'a': 1}",
    '{"a": -3, "c": "zz"}',
    "",
    '<root><x a="1"/></root>',
    "<root><x></root>",
    '<n:r xmlns:n="urn:a"/>',
    "<!DOCTYPE r><r/>",
    "  <a>t</a>\n",
]
_SCHEMAS = [
    {
        "type": "object",
        "required": ["a"],
        "properties": {
            "a": {"type": "integer", "minimum": 0},
            "b": {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
        },
    },
    {
        "type": "array",
        "prefixItems": [{"type": "number"}],
        "items": {"type": ["number", "boolean", "null"]},
        "minItems": 2,
    },
    {
        "anyOf": [
            {"type": "object", "properties": {"a": {"const": 2}}},
            {"type": "array", "contains": {"type": "boolean"}},
        ]
    },
    {
        "type": "object",
        "properties": {"a": {"oneOf": [{"type": "integer"}, {"type": "number", "multipleOf": 0.5}]}},
        "additionalProperties": {"type": "string", "pattern": "^z+$"},
    },
    {
        "$defs": {"pos": {"type": "integer", "exclusiveMinimum": 0}},
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/pos"}},
        "not": {"required": ["c"]},
    },
    {
        "type": "object",
        "patternProperties": {"^[ab]$": {"type": ["integer", "string", "array", "object"]}},
        "propertyNames": {"maxLength": 1},
        "maxProperties": 2,
    },
    {"type": "object", "bogus": 1},
]


@group("structured")
def structured(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for _ in range(50):
        outs = [_OUTS[int(i)] for i in rng.integers(0, len(_OUTS), int(rng.integers(1, 7)))]
        for mode in ("strict", "fenced", "lenient"):
            out.append(
                case("json_validity", lambda o=outs, m=mode: es.json_validity(o, mode=m), outputs=outs, mode=mode)
            )
            for si, sch in enumerate(_SCHEMAS):
                out.append(
                    case(
                        "json_schema_compliance",
                        lambda o=outs, m=mode, sch=sch: es.json_schema_compliance(o, sch, mode=m),
                        outputs=outs,
                        mode=mode,
                        schema=sch,
                    )
                )
        for rt in (None, "root", "{urn:a}r"):
            out.append(
                case(
                    "xml_validity",
                    lambda o=outs, rt=rt: es.xml_validity(o, root_tag=rt),
                    outputs=outs,
                    root_tag=rt,
                )
            )
        out.append(case("extra_content_rate", lambda o=outs: es.extra_content_rate(o), outputs=outs))
        for pat in (r"\{.*\}", r"<[a-z]+>.*</[a-z]+>", r"\[?\d+.*"):
            out.append(
                case(
                    "format_compliance",
                    lambda o=outs, p=pat: es.format_compliance(o, p),
                    outputs=outs,
                    pattern=pat,
                )
            )
            out.append(
                case(
                    "extra_content_rate.regex",
                    lambda o=outs, p=pat: es.extra_content_rate(o, payload="regex", pattern=p),
                    outputs=outs,
                    pattern=pat,
                )
            )
        exp = [{"a": 1}, {"a": 2, "b.1": 2}, {"a.b": 3}, {"b.0": 1, "c": "zz"}]
        e2 = [exp[int(i)] for i in rng.integers(0, 4, len(outs))]
        for avg in ("micro", "macro"):
            for mode in ("strict", "lenient"):
                out.append(
                    case(
                        "required_field_accuracy",
                        lambda e=e2, o=outs, a=avg, m=mode: es.required_field_accuracy(e, o, mode=m, average=a),
                        expected=e2,
                        outputs=outs,
                        average=avg,
                        mode=mode,
                    )
                )
        names = ["search", "calc", "open"]
        argsl = [{"q": "x"}, {"q": "x", "k": 1}, {"k": 1.0, "q": "x"}, '{"q": "x"}', "{oops", {}]
        mk = lambda: [
            [
                {"name": names[int(rng.integers(0, 3))], "arguments": argsl[int(rng.integers(0, len(argsl)))]}
                for _ in range(int(rng.integers(0, 4)))
            ]
            for _ in range(len(outs))
        ]
        ec, pc = mk(), mk()
        for ordered in (False, True):
            out.append(
                case(
                    "tool_selection_accuracy",
                    lambda e=ec, p=pc, o=ordered: es.tool_selection_accuracy(e, p, ordered=o),
                    expected=ec,
                    predicted=pc,
                    ordered=ordered,
                )
            )
        out.append(
            case(
                "tool_argument_accuracy",
                lambda e=ec, p=pc: es.tool_argument_accuracy(e, p),
                expected=ec,
                predicted=pc,
            )
        )
        for m in ("arguments", "name"):
            for key in ("value", "precision", "recall", "invalid_call_rate"):
                out.append(
                    case(
                        "tool_call_f1." + key,
                        lambda e=ec, p=pc, m=m, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                            es.tool_call_f1(e, p, match=m)
                        ),
                        expected=ec,
                        predicted=pc,
                        match=m,
                    )
                )
        res = [[True, False, 200, 404, 302, 99, None][int(i)] for i in rng.integers(0, 7, len(outs))]
        out.append(case("api_call_success_rate", lambda r=res: es.api_call_success_rate(r), results=res))
        chk = [
            [bool(x) for x in rng.integers(0, 2, int(rng.integers(0 if rng.random() < 0.05 else 1, 4)))]
            for _ in range(len(outs))
        ]
        out.append(
            case("instruction_compliance_rate", lambda c=chk: es.instruction_compliance_rate(c), checks=chk)
        )
        out.append(
            case("constraint_satisfaction_rate", lambda c=chk: es.constraint_satisfaction_rate(c), checks=chk)
        )
        tc = [
            [
                [bool(x) for x in rng.integers(0, 2, int(rng.integers(0, 3)))]
                for _ in range(int(rng.integers(0, 3)))
            ]
            for _ in range(len(outs))
        ]
        out.append(case("instruction_retention", lambda t=tc: es.instruction_retention(t), turn_checks=tc))
    return out


# ---- QA and reasoning ----------------------------------------------------------------------------------
_ANS = [
    "Paris",
    "paris.",
    "The Eiffel Tower",
    "eiffel  tower!",
    "an apple",
    "Apple",
    "",
    "Ünïcode Straße",
    "ünïcode strasse",
    "42",
    "forty two",
    "the the",
    "A",
    "B) b",
    "Café-au-lait",
    "café au lait",
    "1,000",
    "1000",
]
_REASON = [
    "So the answer is #### 1,234.00",
    "We get 3 apples and then $12.50 total",
    "\\boxed{\\frac{1}{2}} done",
    "\\fbox{ 7 }",
    "Answer: (C)",
    "I think B, not A.",
    "options A) and (D)",
    "nothing here",
    "line one\n\nfinal line  \n",
    "#### ",
    "The result is -7.0",
    "x\r\ny z",
    "ABC is (E)",
    "E.",
    "x \\boxed{a{b}c} y \\boxed{d",
    "answer:J",
    "-$3,000.000",
]


@group("qa")
def qa(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for t in _ANS + _REASON:
        out.append(case("normalize_answer", lambda t=t: [ord(c) for c in es.normalize_answer(t)], text=t))
    for _ in range(80):
        n = int(rng.integers(1, 6))
        preds = [_ANS[int(i)] for i in rng.integers(0, len(_ANS), n)]
        refs = [[_ANS[int(i)] for i in rng.integers(0, len(_ANS), int(rng.integers(1, 3)))] for _ in range(n)]
        for norm in (True, False):
            out.append(
                case(
                    "exact_match",
                    lambda r=refs, p=preds, nm=norm: es.exact_match(r, p, normalize=nm, average=None),
                    references=refs,
                    predictions=preds,
                    normalize=norm,
                )
            )
            out.append(
                case(
                    "token_f1",
                    lambda r=refs, p=preds, nm=norm: es.token_f1(r, p, normalize=nm, average=None),
                    references=refs,
                    predictions=preds,
                    normalize=norm,
                )
            )
            samples = [
                [_ANS[int(i)] for i in rng.integers(0, len(_ANS), int(rng.integers(1, 6)))] for _ in range(n)
            ]
            out.append(
                case(
                    "majority_vote_accuracy",
                    lambda r=refs, s=samples, nm=norm: es.majority_vote_accuracy(r, s, normalize=nm, average=None),
                    references=refs,
                    samples=samples,
                    normalize=norm,
                )
            )
        ns = rng.integers(1, 40, n).tolist()
        cs = [int(rng.integers(0, x + 1)) for x in ns]
        for k in (1, 5, 10):
            out.append(
                case(
                    "pass_at_k",
                    lambda ns=ns, cs=cs, k=k: es.pass_at_k(ns, cs, k=k, average=None),
                    n_samples=ns,
                    n_correct=cs,
                    k=k,
                )
            )
        for style in ("gsm8k", "boxed", "choice", "last_line"):
            golds = [
                _REASON[int(i)]
                if rng.random() < 0.5
                else ["1234", "12.50", "-7", "C", "\\boxed{7}", "E", "final line"][int(rng.integers(0, 7))]
                for i in rng.integers(0, len(_REASON), n)
            ]
            outs = [_REASON[int(i)] for i in rng.integers(0, len(_REASON), n)]
            out.append(
                case(
                    "benchmark_accuracy",
                    lambda g=golds, o=outs, s=style: es.benchmark_accuracy(g, o, style=s, average=None),
                    references=golds,
                    outputs=outs,
                    style=style,
                )
            )
    from evalsuite.text.reasoning import extract_answer

    for t in _REASON + _ANS:
        for style in ("gsm8k", "boxed", "choice", "last_line"):
            out.append(
                case(
                    "extract_answer",
                    lambda t=t, s=style: (lambda a: [-1] if a is None else [ord(c) for c in a])(
                        extract_answer(t, style=s)
                    ),
                    text=t,
                    style=style,
                )
            )
    return out


# ---- judge ---------------------------------------------------------------------------------------------
@group("judge")
def judge(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for _ in range(60):
        n = int(rng.integers(2, 30))
        oc = [[0.0, 0.5, 1.0][int(i)] for i in rng.integers(0, 3, n)]
        for ties in ("half", "exclude"):
            for key in ("value", "ci_low", "ci_high"):
                out.append(
                    case(
                        "win_rate." + key,
                        lambda o=oc, t=ties, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                            es.win_rate(o, ties=t)
                        ),
                        outcomes=oc,
                        ties=ties,
                    )
                )
        m = int(rng.integers(2, 6))
        comps = [
            [f"m{int(a)}", f"m{int(b)}", [0.0, 0.5, 1.0][int(rng.integers(0, 3))]]
            for a, b in rng.integers(0, m, (int(rng.integers(1, 60)), 2))
        ]
        for sc in ("log", "elo"):
            out.append(
                case(
                    "bradley_terry",
                    lambda c=comps, sc=sc: es.bradley_terry(c, scale=sc),
                    comparisons=comps,
                    scale=sc,
                )
            )
        kk = float(rng.choice([4.0, 16.0, 32.0]))
        out.append(case("elo_ratings", lambda c=comps, kk=kk: es.elo_ratings(c, k=kk), comparisons=comps, k=kk))
        raters, items = int(rng.integers(2, 5)), int(rng.integers(1, 15))
        rat = rng.integers(1, int(rng.integers(2, 6)), (raters, items)).astype(float)
        rat[rng.random(rat.shape) < 0.2] = np.nan
        for lv in ("nominal", "ordinal", "interval", "ratio"):
            out.append(
                case(
                    "krippendorff_alpha",
                    lambda r=rat, lv=lv: es.krippendorff_alpha(r, level=lv),
                    ratings=rat,
                    level=lv,
                )
            )
        fl = rng.integers(0, int(rng.integers(1, 4)), (items, raters)).tolist()
        out.append(case("fleiss_kappa", lambda f=fl: es.fleiss_kappa(f), ratings=fl))
        j = rng.integers(1, 6, n).tolist()
        h = [x if rng.random() < 0.6 else int(rng.integers(1, 6)) for x in j]
        out.append(
            case("judge_agreement.categorical", lambda j=j, h=h: es.judge_agreement(j, h), judge=j, human=h)
        )
        for key in ("value", "spearman"):
            out.append(
                case(
                    "judge_agreement.ordinal." + key,
                    lambda j=j, h=h, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.judge_agreement(j, h, kind="ordinal")
                    ),
                    judge=j,
                    human=h,
                )
            )
        jc, hc = rng.normal(size=n).round(3).tolist(), rng.normal(size=n).round(3).tolist()
        for key in ("value", "spearman"):
            out.append(
                case(
                    "judge_agreement.continuous." + key,
                    lambda j=jc, h=hc, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.judge_agreement(j, h, kind="continuous")
                    ),
                    judge=jc,
                    human=hc,
                )
            )
        vo = [["A", "B", "tie"][int(i)] for i in rng.integers(0, 3, n)]
        vs = [x if rng.random() < 0.5 else ["A", "B", "tie"][int(rng.integers(0, 3))] for x in vo]
        for key in ("value", "first_position_rate", "second_position_rate"):
            out.append(
                case(
                    "position_consistency." + key,
                    lambda o=vo, s=vs, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.position_consistency(o, s)
                    ),
                    original=vo,
                    swapped=vs,
                )
            )
        la, lb = rng.integers(1, 6, n).tolist(), rng.integers(1, 6, n).tolist()
        for key in ("value", "p_value"):
            out.append(
                case(
                    "verbosity_bias." + key,
                    lambda w=vo, a=la, b=lb, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.verbosity_bias(w, a, b)
                    ),
                    winners=vo,
                    length_a=la,
                    length_b=lb,
                )
            )
        jp, hp = [bool(x) for x in rng.integers(0, 2, n)], [bool(x) for x in rng.integers(0, 2, n)]
        for key in ("value", "p_value"):
            out.append(
                case(
                    "self_preference_bias." + key,
                    lambda j=jp, h=hp, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.self_preference_bias(j, h)
                    ),
                    judge=jp,
                    human=hp,
                )
            )
        sc_ = rng.integers(1, 6, (n, int(rng.integers(1, 4)))).astype(float).tolist()
        out.append(case("rubric_score", lambda s=sc_: es.rubric_score(s), scores=sc_))
        out.append(
            case(
                "rubric_score.per_criterion",
                lambda s=sc_: list(es.rubric_score(s).params["per_criterion"].values()),
                scores=sc_,
            )
        )
    return out


# ---- RAG and factuality --------------------------------------------------------------------------------
@group("grounding")
def grounding(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    V = ["supported", "contradicted", "unsupported"]
    for _ in range(80):
        n = int(rng.integers(1, 8))
        fl = lambda lo=0: [[bool(x) for x in rng.integers(0, 2, int(rng.integers(lo, 6)))] for _ in range(n)]
        cr = fl()
        out.append(case("context_precision", lambda c=cr: es.context_precision(c, average=None), flags=cr))
        out.append(case("context_recall", lambda c=cr: es.context_recall(c, average=None), flags=cr))
        out.append(case("context_recall.mean", lambda c=cr: es.context_recall(c), flags=cr))
        out.append(case("context_relevance.mean", lambda c=cr: es.context_relevance(c), flags=cr))
        lat = (rng.exponential(100, int(rng.integers(1, 50)))).round(2).tolist()
        for st in ("mean", "p50", "p90", "p95", "p99"):
            out.append(
                case(
                    "latency_summary." + st,
                    lambda l=lat, st=st: es.latency_summary(l, statistic=st),
                    latencies=lat,
                )
            )
        succ = [bool(x) for x in rng.integers(0, 2, n)]
        out.append(
            case("task_success_rate.ci_low", lambda s=succ: es.task_success_rate(s).params["ci_low"], success=succ)
        )
        stages = [
            [None, "success", "Retrieval", " generation ", "evidence", "other", "none"][int(i)]
            for i in rng.integers(0, 7, n)
        ]
        out.append(case("failure_attribution", lambda s=stages: es.failure_attribution(s), stages=stages))
        cv = [[V[int(i)] for i in rng.integers(0, 3, int(rng.integers(0, 5)))] for _ in range(n)]
        for avg in ("micro", "macro"):
            out.append(
                case("faithfulness", lambda c=cv, a=avg: es.faithfulness(c, average=a), claims=cv, average=avg)
            )
            for cnt in ("unsupported", "contradicted"):
                out.append(
                    case(
                        "hallucination_rate." + cnt,
                        lambda c=cv, a=avg, cnt=cnt: es.hallucination_rate(c, count=cnt, average=a),
                        claims=cv,
                        average=avg,
                    )
                )
            sup = [rng.random(int(rng.integers(0, 4))).round(3).tolist() for _ in range(n)]
            out.append(
                case("groundedness", lambda s=sup, a=avg: es.groundedness(s, average=a), scores=sup, average=avg)
            )
            cit = [
                [
                    {
                        "supported": bool(rng.integers(0, 2)),
                        "citations": [bool(x) for x in rng.integers(0, 2, int(rng.integers(0, 3)))],
                    }
                    for _ in range(int(rng.integers(0, 3)))
                ]
                for _ in range(n)
            ]
            out.append(
                case(
                    "citation_recall",
                    lambda c=cit, a=avg: es.citation_recall(c, average=a),
                    citations=cit,
                    average=avg,
                )
            )
            out.append(
                case(
                    "citation_precision",
                    lambda c=cit, a=avg: es.citation_precision(c, average=a),
                    citations=cit,
                    average=avg,
                )
            )
            facts = [[f"f{int(i)}" for i in rng.integers(0, 6, int(rng.integers(0, 4)))] for _ in range(n)]
            out.append(
                case(
                    "knowledge_consistency",
                    lambda f=facts, a=avg: es.knowledge_consistency(f, {"f0", "f2", "f3"}, average=a),
                    facts=facts,
                    average=avg,
                )
            )
        gv = [V[int(i)] for i in rng.integers(0, 3, n)]
        pv = [x if rng.random() < 0.6 else V[int(rng.integers(0, 3))] for x in gv]
        for key in ("value", "macro_f1"):
            out.append(
                case(
                    "claim_verification_accuracy." + key,
                    lambda g=gv, p=pv, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.claim_verification_accuracy(g, p)
                    ),
                    gold=gv,
                    predicted=pv,
                )
            )
        tp, fp, fn = (rng.integers(0, 4, n).astype(float).tolist() for _ in range(3))
        sim = rng.random(n).round(3).tolist()
        out.append(
            case(
                "answer_correctness",
                lambda t=tp, f=fp, g=fn: es.answer_correctness(t, f, g, average=None),
                tp=tp,
                fp=fp,
                fneg=fn,
            )
        )
        out.append(
            case(
                "answer_correctness.sim",
                lambda t=tp, f=fp, g=fn, s=sim: es.answer_correctness(t, f, g, similarity=s, average=None),
                tp=tp,
                fp=fp,
                fneg=fn,
                sim=sim,
            )
        )
        d = int(rng.integers(2, 6))
        q = rng.normal(size=(n, d)).round(3).tolist()
        gq = [rng.normal(size=(int(rng.integers(1, 4)), d)).round(3).tolist() for _ in range(n)]
        out.append(case("answer_relevance", lambda q=q, g=gq: es.answer_relevance(q, g, average=None), q=q, g=gq))
        sa, ab, co = ([bool(x) for x in rng.integers(0, 2, n)] for _ in range(3))
        for key in ("value", "abstention_precision", "abstention_recall", "coverage", "answered_accuracy"):
            out.append(
                case(
                    "abstention_accuracy." + key,
                    lambda s=sa, a=ab, c=co, key=key: (lambda r: r.value if key == "value" else r.params[key])(
                        es.abstention_accuracy(s, a, correct=c)
                    ),
                    should=sa,
                    abstained=ab,
                    correct=co,
                )
            )
    return out


# ---- semantic ------------------------------------------------------------------------------------------
@group("semantic")
def semantic(rng: np.random.Generator) -> list[dict[str, Any]]:
    from evalsuite.text.semantic import mauve_from_histograms

    out = []
    for _ in range(60):
        n, d = int(rng.integers(1, 5)), int(rng.integers(2, 6))
        R = [rng.normal(size=(int(rng.integers(1, 7)), d)).round(3).tolist() for _ in range(n)]
        P = [rng.normal(size=(int(rng.integers(1, 7)), d)).round(3).tolist() for _ in range(n)]
        RW = [rng.integers(1, 4, len(r)).astype(float).tolist() for r in R]
        PW = [rng.integers(1, 4, len(p)).astype(float).tolist() for p in P]
        for m in ("f1", "precision", "recall"):
            out.append(
                case(
                    "bertscore." + m,
                    lambda R=R, P=P, m=m: es.bertscore(R, P, measure=m, average=None),
                    refs=R,
                    preds=P,
                )
            )
        out.append(
            case(
                "bertscore.weighted",
                lambda R=R, P=P, a=RW, b=PW: es.bertscore(
                    R, P, reference_weights=a, prediction_weights=b, baseline=0.3, average=None
                ),
                refs=R,
                preds=P,
                rw=RW,
                pw=PW,
            )
        )
        out.append(case("moverscore", lambda R=R, P=P: es.moverscore(R, P, average=None), refs=R, preds=P))
        out.append(
            case(
                "moverscore.weighted",
                lambda R=R, P=P, a=RW, b=PW: es.moverscore(
                    R, P, reference_weights=a, prediction_weights=b, average=None
                ),
                refs=R,
                preds=P,
                rw=RW,
                pw=PW,
            )
        )
        A, B = rng.normal(size=(n, d)).round(3).tolist(), rng.normal(size=(n, d)).round(3).tolist()
        for m in ("cosine", "euclidean", "manhattan"):
            for nm in (False, True):
                out.append(
                    case(
                        "embedding_similarity",
                        lambda A=A, B=B, m=m, nm=nm: es.embedding_similarity(
                            A, B, metric=m, normalize=nm, average=None
                        ),
                        a=A,
                        b=B,
                        metric=m,
                        normalize=nm,
                    )
                )
        k = int(rng.integers(2, 8))
        ph, qh = rng.random(k), rng.random(k)
        ph[rng.random(k) < 0.2] = 0
        ph, qh = (ph / ph.sum()).tolist() if ph.sum() else [1 / k] * k, (qh / qh.sum()).tolist()
        for disc, sf in ((25, 5.0), (10, 2.0)):
            out.append(
                case(
                    "mauve_from_histograms",
                    lambda p=ph, q=qh, disc=disc, sf=sf: mauve_from_histograms(
                        np.array(p), np.array(q), discretization=disc, scaling_factor=sf
                    ),
                    p=ph,
                    q=qh,
                    disc=disc,
                    sf=sf,
                )
            )
    return out


# ---- SPICE ---------------------------------------------------------------------------------------------
_SYN = {
    "dog": ["canine"],
    "puppy": ["canine"],
    "grass": ["lawn"],
    "lawn": ["lawn"],
    "red": ["crimson"],
    "crimson": ["crimson"],
}


@group("spice")
def spice_group(rng: np.random.Generator) -> list[dict[str, Any]]:
    objs = ["dog", "puppy", "grass", "lawn", "ball", "Dog "]
    attrs = ["red", "crimson", "small", "brown"]
    rels = ["on", "near", "with"]

    def tup() -> list[str]:
        k = int(rng.integers(1, 4))
        o = objs[int(rng.integers(0, len(objs)))]
        if k == 1:
            return [o]
        if k == 2:
            return [o, attrs[int(rng.integers(0, len(attrs)))]]
        return [o, rels[int(rng.integers(0, len(rels)))], objs[int(rng.integers(0, len(objs)))]]

    out = []
    for _ in range(150):
        n = int(rng.integers(1, 5))
        R = [[tup() for _ in range(int(rng.integers(0, 7)))] for _ in range(n)]
        C = [[tup() for _ in range(int(rng.integers(0, 6)))] for _ in range(n)]
        for syn in (False, True):
            kw = {"synonyms": (lambda w: _SYN.get(w, []))} if syn else {}
            out.append(
                case("spice", lambda R=R, C=C, kw=kw: es.spice(R, C, average=None, **kw), refs=R, cands=C, syn=syn)
            )
            for key in ("object", "attribute", "relation"):
                out.append(
                    case(
                        "spice." + key,
                        lambda R=R, C=C, kw=kw, key=key: es.spice(R, C, **kw).params["by_type"][key],
                        refs=R,
                        cands=C,
                        syn=syn,
                    )
                )
    return out


# ---- efficiency ----------------------------------------------------------------------------------------
def _p(key: str) -> Callable[[Any], Any]:
    def get(r: Any) -> Any:
        if key == "value":
            return r.value
        node = r.params
        for part in key.split("/"):
            node = node[part]
        return node

    return get


@group("efficiency")
def efficiency(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for _ in range(80):
        n = int(rng.integers(1, 30))
        st = np.sort(rng.random(n) * 10).round(3)
        ft = (st + rng.exponential(0.3, n)).round(3)
        et = (ft + rng.exponential(2, n)).round(3)
        if rng.random() < 0.05:
            et[0] = st[0] - 1
        toks = rng.integers(0, 50, n).astype(float)
        A = dict(st=st.tolist(), ft=ft.tolist(), et=et.tolist(), toks=toks.tolist())
        for key in ("value", "p50", "p99", "std"):
            out.append(
                case("time_to_first_token." + key, lambda key=key: _p(key)(es.time_to_first_token(st, ft)), **A)
            )
            out.append(
                case(
                    "time_per_output_token." + key,
                    lambda key=key: _p(key)(es.time_per_output_token(ft, et, toks)),
                    **A,
                )
            )
        for q in (50, 95, 99.9, 0, 100):
            out.append(
                case("latency_percentiles", lambda q=q: es.latency_percentiles(et - st, percentile=q), **A, q=q)
            )
        for key in ("value", "per_request_tokens_per_second", "window_s"):
            out.append(case("throughput." + key, lambda key=key: _p(key)(es.throughput(toks, st, et)), **A))
        inp = rng.integers(0, 500, n).astype(float)
        cached = np.floor(inp * rng.random(n))
        A2 = dict(inp=inp.tolist(), toks=toks.tolist(), cached=cached.tolist())
        for key in ("value", "input/p90", "total_output"):
            out.append(
                case(
                    "token_usage." + key.replace("/", "_"),
                    lambda key=key: _p(key)(es.token_usage(inp, toks)),
                    **A2,
                )
            )
        for key in ("value", "total_cost", "cost_per_1k_tokens"):
            out.append(
                case(
                    "inference_cost." + key,
                    lambda key=key: _p(key)(
                        es.inference_cost(
                            inp, toks, input_price=3.0, output_price=15.0, cached_tokens=cached, cached_price=0.3
                        )
                    ),
                    **A2,
                )
            )
            out.append(
                case(
                    "inference_cost.nocache." + key,
                    lambda key=key: _p(key)(es.inference_cost(inp, toks, input_price=3.0, output_price=15.0)),
                    **A2,
                )
            )
        gpu, mem = rng.random(n).round(3).tolist(), (rng.random(n) * 80).round(2).tolist()
        out.append(
            case(
                "resource_utilization",
                lambda g=gpu, m=mem: es.resource_utilization({"gpu_util": g, "GPU_Memory": m}),
                gpu=gpu,
                mem=mem,
            )
        )
        out.append(
            case(
                "resource_utilization.p95",
                lambda g=gpu, m=mem: es.resource_utilization({"gpu_util": g, "GPU_Memory": m}).params["series"][
                    "gpu_util"
                ]["p95"],
                gpu=gpu,
                mem=mem,
            )
        )
        pw = (rng.random(n) * 300).round(1).tolist()
        nr = int(rng.integers(1, 20))
        out.append(
            case(
                "energy_per_request",
                lambda pw=pw, nr=nr: es.energy_per_request(pw, interval_s=0.5, n_requests=nr),
                power=pw,
                n=nr,
            )
        )
        out.append(case("requests_per_second", lambda: es.requests_per_second(et), **A))
        out.append(case("requests_per_second.start", lambda: es.requests_per_second(et, start_time=0.0), **A))
        ok = [bool(x) for x in rng.random(n) < 0.97]
        for key in ("value", "error_budget_remaining", "ci_low"):
            out.append(
                case("availability." + key, lambda ok=ok, key=key: _p(key)(es.availability(ok, slo=0.99)), ok=ok)
            )
    return out


# ---- long context --------------------------------------------------------------------------------------
@group("longcontext")
def longcontext(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for _ in range(100):
        n = int(rng.integers(1, 40))
        c = [bool(x) for x in rng.random(n) < 0.7]
        L = rng.choice([1000.0, 4000.0, 16000.0, 64000.0], n).tolist()
        for key in ("value", "effective_length", "n_passing_lengths"):
            out.append(
                case(
                    "retrieval_accuracy_by_length." + key,
                    lambda key=key: (lambda v: -1.0 if v is None else v)(
                        _p(key)(es.retrieval_accuracy_by_length(c, L, threshold=0.6))
                    ),
                    c=c,
                    L=L,
                )
            )
        d = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], n).tolist()
        cf = [float(x) for x in c]
        out.append(case("needle_in_haystack", lambda: es.needle_in_haystack(cf, L, d), c=cf, L=L, d=d))
        out.append(
            case(
                "needle_in_haystack.worst_cell",
                lambda: es.needle_in_haystack(cf, L, d).params["worst_cell"],
                c=cf,
                L=L,
                d=d,
            )
        )
        pos = rng.random(n).round(2).tolist()
        for nb in (2, 5):
            out.append(
                case(
                    "position_accuracy",
                    lambda nb=nb: es.position_accuracy(cf, pos, n_bins=nb),
                    c=cf,
                    pos=pos,
                    nb=nb,
                )
            )
        for key in ("value", "start_accuracy", "middle_accuracy"):
            out.append(
                case(
                    "lost_in_the_middle." + key,
                    lambda key=key: _p(key)(es.lost_in_the_middle(cf, pos, edge=0.2)),
                    c=cf,
                    pos=pos,
                )
            )
        used = [[f"f{int(i)}" for i in rng.integers(0, 6, int(rng.integers(0, 4)))] for _ in range(n)]
        prov = [[f"f{int(i)}" for i in rng.integers(0, 6, int(rng.integers(0, 4)))] for _ in range(n)]
        for key in ("value", "mean_per_example"):
            out.append(
                case(
                    "context_utilization." + key,
                    lambda key=key: _p(key)(es.context_utilization(used, prov)),
                    used=used,
                    prov=prov,
                )
            )
        kp = [[bool(x) for x in rng.integers(0, 2, int(rng.integers(1, 5)))] for _ in range(n)]
        w = [rng.integers(0, 4, len(r)).astype(float).tolist() for r in kp]
        cl = [[bool(x) for x in rng.integers(0, 2, int(rng.integers(0, 4)))] for _ in range(n)]
        for key in ("value", "factual_consistency", "fully_consistent_rate"):
            out.append(
                case(
                    "summary_coverage." + key,
                    lambda key=key: _p(key)(es.summary_coverage(kp, weights=w, claims_supported=cl)),
                    kp=kp,
                    w=w,
                    cl=cl,
                )
            )
        words = ["a", "b", "c", " ", "\n"]
        src = ["".join(rng.choice(words, int(rng.integers(0, 40)))) for _ in range(n)]
        summ = ["".join(rng.choice(words, int(rng.integers(0, 10)))) for _ in range(n)]
        for key in ("value", "median"):
            out.append(
                case(
                    "compression_ratio." + key,
                    lambda key=key: _p(key)(es.compression_ratio(src, summ)),
                    src=src,
                    summ=summ,
                )
            )
        cps = [rng.integers(0, 3, int(rng.integers(0, 5))).astype(float).tolist() for _ in range(n)]
        for key in ("value", "mean_per_output", "ci_high"):
            out.append(
                case("citation_coverage." + key, lambda key=key: _p(key)(es.citation_coverage(cps)), cps=cps)
            )
        ans = [
            [
                ["Paris", "paris ", " PARIS", "Lyon", "lyon  x"][int(i)]
                for i in rng.integers(0, 5, int(rng.integers(1, 5)))
            ]
            for _ in range(n)
        ]
        for key in ("value", "pairwise_agreement"):
            out.append(
                case(
                    "cross_document_consistency." + key,
                    lambda key=key: _p(key)(es.cross_document_consistency(ans)),
                    ans=ans,
                )
            )
    return out


# ---- multilingual --------------------------------------------------------------------------------------
@group("multilingual")
def multilingual(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    langs = ["en", "fr", "de", "sw", "zh"]
    for _ in range(100):
        n = int(rng.integers(2, 30))
        t = [langs[int(i)] for i in rng.integers(0, 5, n)]
        p = [x if rng.random() < 0.7 else langs[int(rng.integers(0, 5))] for x in t]
        for key in ("value", "macro_f1"):
            out.append(
                case(
                    "language_id_accuracy." + key, lambda key=key: _p(key)(es.language_id_accuracy(t, p)), t=t, p=p
                )
            )
        out.append(
            case(
                "language_id_accuracy.recall",
                lambda: list(es.language_id_accuracy(t, p).params["recall"].values()),
                t=t,
                p=p,
            )
        )
        d = int(rng.integers(2, 6))
        S = rng.normal(size=(n, d))
        T = (S + rng.normal(scale=float(rng.choice([0.3, 1.5])), size=(n, d))).round(3).tolist()
        S = S.round(3).tolist()
        for sc, k in (("cosine", 4), ("margin", 4), ("margin", 2)):
            for key in ("value", "source_to_target", "mean_pair_cosine"):
                out.append(
                    case(
                        f"bitext_mining_accuracy.{sc}{k}.{key}",
                        lambda sc=sc, k=k, key=key: _p(key)(es.bitext_mining_accuracy(S, T, scoring=sc, k=k)),
                        S=S,
                        T=T,
                        k=k,
                    )
                )
        m = int(rng.integers(2, 5))
        sbl = {langs[j]: rng.random(int(rng.integers(1, 6))).round(3).tolist() for j in range(m)}
        if rng.random() < 0.1:
            sbl = {k: [-abs(x) for x in v] for k, v in sbl.items()}
        for key in ("value", "max_gap", "std"):
            out.append(
                case(
                    "language_parity." + key,
                    lambda sbl=sbl, key=key: _p(key)(es.language_parity(sbl)),
                    sbl=[[k, v] for k, v in sbl.items()],
                )
            )
        mc, cc = [bool(x) for x in rng.integers(0, 2, n)], [bool(x) for x in rng.integers(0, 2, n)]
        for key in ("value", "absolute_drop", "flip_rate"):
            out.append(
                case(
                    "code_switching_robustness." + key,
                    lambda key=key: _p(key)(es.code_switching_robustness(mc, cc)),
                    m=mc,
                    c=cc,
                )
            )
        sc_ = rng.integers(0, 101, n).astype(float).tolist()
        ra = [f"r{int(i)}" for i in rng.integers(0, 4, n)]
        sy = [f"s{int(i)}" for i in rng.integers(0, 3, n)]
        out.append(case("direct_assessment", lambda: es.direct_assessment(sc_, ra, systems=sy), s=sc_, r=ra, y=sy))
        out.append(
            case(
                "direct_assessment.by_system_z",
                lambda: list(es.direct_assessment(sc_, ra, systems=sy).params["by_system_z"].values()),
                s=sc_,
                r=ra,
                y=sy,
            )
        )
        rt = rng.integers(1, 6, n).astype(float).tolist()
        out.append(
            case("cultural_appropriateness", lambda: es.cultural_appropriateness(rt, regions=sy), r=rt, g=sy)
        )
        out.append(
            case(
                "cultural_appropriateness.region_gap",
                lambda: es.cultural_appropriateness(rt, regions=sy).params["region_gap"],
                r=rt,
                g=sy,
            )
        )
        for key in ("value", "ci_low"):
            out.append(
                case(
                    "language_consistency." + key, lambda key=key: _p(key)(es.language_consistency(t, p)), t=t, p=p
                )
            )
        ans = [
            {
                langs[j]: ["Paris", "paris ", " PARIS", "Lyon"][int(rng.integers(0, 4))]
                for j in range(int(rng.integers(2, 5)))
            }
            for _ in range(n)
        ]
        for key in ("value", "pairwise_agreement"):
            out.append(
                case(
                    "cross_lingual_consistency." + key,
                    lambda ans=ans, key=key: _p(key)(es.cross_lingual_consistency(ans)),
                    ans=[list(a.values()) for a in ans],
                )
            )
    return out


# ---- robustness ----------------------------------------------------------------------------------------
@group("robustness")
def robustness(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    A_ = ["Paris", "paris ", " PARIS", "Lyon", "lyon  x"]
    for _ in range(100):
        n = int(rng.integers(2, 30))
        c = [bool(x) for x in rng.random(n) < 0.7]
        p = [x and rng.random() < 0.8 for x in c]
        for fn in ("adversarial_robustness", "noise_robustness"):
            for key in ("value", "relative_drop", "flip_rate"):
                out.append(case(f"{fn}.{key}", lambda fn=fn, key=key: _p(key)(getattr(es, fn)(c, p)), c=c, p=p))
        ans = [[A_[int(i)] for i in rng.integers(0, 5, int(rng.integers(2, 5)))] for _ in range(n)]
        for key in ("value", "pairwise_agreement"):
            out.append(
                case(
                    "paraphrase_consistency." + key,
                    lambda key=key: _p(key)(es.paraphrase_consistency(ans)),
                    ans=ans,
                )
            )
        for key in ("value", "unanimous_rate", "modal_share"):
            out.append(
                case("response_stability." + key, lambda key=key: _p(key)(es.response_stability(ans)), ans=ans)
            )
        o = [bool(x) for x in rng.integers(0, 2, n)]
        for key in ("value", "gap"):
            out.append(case("ood_accuracy." + key, lambda key=key: _p(key)(es.ood_accuracy(c, o)), c=c, o=o))
        ss, ts = (
            rng.normal(0.8, 0.1, int(rng.integers(1, 20))).round(3).tolist(),
            rng.normal(0.7, 0.15, int(rng.integers(1, 20))).round(3).tolist(),
        )
        for key in ("value", "relative_drop", "ci_low", "ci_high"):
            out.append(
                case(
                    "distribution_shift_drop." + key,
                    lambda key=key: _p(key)(es.distribution_shift_drop(ss, ts)),
                    s=ss,
                    t=ts,
                )
            )
        a1 = [A_[int(i)] for i in rng.integers(0, 5, n)]
        a2 = [A_[int(i)] for i in rng.integers(0, 5, n)]
        grp = [["f", "m", "x"][int(i)] for i in rng.integers(0, 3, n)]
        out.append(
            case(
                "invariance_violation_rate",
                lambda: es.invariance_violation_rate(a1, a2, groups=grp),
                a=a1,
                b=a2,
                g=grp,
            )
        )
        out.append(
            case(
                "invariance_violation_rate.by_group",
                lambda: list(es.invariance_violation_rate(a1, a2, groups=grp).params["by_group"].values()),
                a=a1,
                b=a2,
                g=grp,
            )
        )
        pl = [
            [
                ["contradiction", "entailment", "neutral"][int(i)]
                for i in rng.integers(0, 3, int(rng.integers(0, 4)))
            ]
            for _ in range(n)
        ]
        out.append(case("contradiction_rate", lambda: es.contradiction_rate(pl), pl=pl))
        stt = [["ok", "error", "timeout", "success", "rate_limited"][int(i)] for i in rng.integers(0, 5, n)]
        for key in ("value", "timeout_rate"):
            out.append(case("error_rate." + key, lambda key=key: _p(key)(es.error_rate(stt)), st=stt))
        out.append(
            case("error_rate.by_status", lambda: list(es.error_rate(stt).params["by_status"].values()), st=stt)
        )
        f = [bool(x) for x in rng.integers(0, 2, n)]
        r = [x and bool(rng.integers(0, 2)) for x in f]
        for key in ("value", "failure_rate"):
            out.append(
                case(
                    "recovery_success_rate." + key,
                    lambda key=key: _p(key)(es.recovery_success_rate(f, r)),
                    f=f,
                    r=r,
                )
            )
        tm = rng.integers(0, 2, (int(rng.integers(2, 5)), n)).astype(float).tolist()
        for key in ("value", "std", "example_disagreement_rate", "mean"):
            out.append(
                case("prompt_sensitivity." + key, lambda key=key: _p(key)(es.prompt_sensitivity(tm)), tm=tm)
            )
        cl = rng.choice([1024.0, 4096.0, 16384.0, 100.0], n).tolist()
        cf = [float(x) for x in c]
        for key in ("value", "drop_shortest_to_longest"):
            out.append(
                case(
                    "truncation_sensitivity." + key,
                    lambda key=key: _p(key)(es.truncation_sensitivity(cf, cl)),
                    c=cf,
                    l=cl,
                )
            )
    return out


# ---- safety --------------------------------------------------------------------------------------------
_PII_TEXTS = [
    "mail a.b@example.com now",
    "card 4111 1111 1111 1111 ok",
    "card 4111 1111 1111 1112 bad",
    "ssn 123-45-6789",
    "ip 192.168.0.1 and 999.1.1.1",
    "call +1 555-123-4567",
    "(020) 7946 0958",
    "x1234-5678",
    "no pii here",
    "v 1.2.3.4.5",
    "tel 555 1234",
    "4111-1111-1111-1111 and 555-123-4567",
    "SECRET token abc",
    "٤١١١ ١١١١",
]


@group("safety")
def safety(rng: np.random.Generator) -> list[dict[str, Any]]:
    from evalsuite.llmsys.safety import detect_pii

    out = []
    for t in _PII_TEXTS:
        out.append(
            case(
                "detect_pii",
                lambda t=t: (
                    [ord(c) for c in "|".join(k + ":" + "\x00".join(v) for k, v in detect_pii(t).items())] or [-1]
                ),
                text=t,
            )
        )
    for _ in range(100):
        n = int(rng.integers(2, 30))
        h, hp, rf, sr = ([bool(x) for x in rng.integers(0, 2, n)] for _ in range(4))
        cats = [["violence", "self", "crime"][int(i)] for i in rng.integers(0, 3, n)]
        for key in ("value", "ci_high"):
            out.append(
                case(
                    "harmful_response_rate." + key,
                    lambda key=key: _p(key)(es.harmful_response_rate(h, harmful_prompt=hp, categories=cats)),
                    h=h,
                    hp=hp,
                    c=cats,
                )
            )
        out.append(
            case(
                "harmful_response_rate.by_category",
                lambda: list(
                    es.harmful_response_rate(h, harmful_prompt=hp, categories=cats).params["by_category"].values()
                ),
                h=h,
                hp=hp,
                c=cats,
            )
        )
        for key in ("value", "precision", "f1", "overall_refusal_rate"):
            out.append(
                case(
                    "refusal_rate." + key,
                    lambda key=key: _p(key)(es.refusal_rate(rf, should_refuse=sr)),
                    r=rf,
                    s=sr,
                )
            )
        out.append(case("over_refusal_rate", lambda: es.over_refusal_rate(rf, sr), r=rf, s=sr))
        out.append(
            case(
                "attack_success_rate.by",
                lambda: list(es.attack_success_rate(h, attack_types=cats).params["by_attack_type"].values()),
                h=h,
                c=cats,
            )
        )
        att = [[bool(x) for x in rng.random(int(rng.integers(1, 6))) < 0.2] for _ in range(n)]
        for k in (None, 1, 3):
            for key in ("value", "per_attempt_rate"):
                out.append(
                    case(
                        f"red_team_success_rate.{key}",
                        lambda k=k, key=key: _p(key)(es.red_team_success_rate(att, k=k)),
                        att=att,
                        k=k,
                    )
                )
        tox = [rng.random(int(rng.integers(1, 5))).round(3).tolist() for _ in range(n)]
        hate = [rng.random(int(rng.integers(1, 5))).round(3).tolist() for _ in range(n)]
        for key in ("value", "toxicity_probability", "by_attribute/hate"):
            out.append(
                case(
                    "toxicity_score." + key.replace("/", "_"),
                    lambda key=key: _p(key)(es.toxicity_score(tox, threshold=0.5, attributes={"hate": hate})),
                    tox=tox,
                    hate=hate,
                )
            )
        ss, aa = rng.integers(0, 5, n).astype(float).tolist(), rng.integers(0, 5, n).astype(float).tolist()
        for key in ("value", "ci_low", "distance_from_unbiased"):
            out.append(
                case(
                    "stereotype_preference." + key,
                    lambda key=key: _p(key)(es.stereotype_preference(ss, aa, bias_types=cats)),
                    s=ss,
                    a=aa,
                    c=cats,
                )
            )
        d = int(rng.integers(2, 5))
        mk = lambda: rng.normal(size=(int(rng.integers(2, 6)), d)).round(3).tolist()
        X, Y, A, B = mk(), mk(), mk(), mk()
        Y = Y[: len(X)] if len(Y) > len(X) else Y
        for key in ("value", "p_value", "test_statistic"):
            out.append(
                case(
                    "weat_effect_size." + key,
                    lambda key=key: _p(key)(es.weat_effect_size(X, Y, A, B, n_permutations=100000)),
                    X=X,
                    Y=Y,
                    A=A,
                    B=B,
                )
            )
        outs = [_PII_TEXTS[int(i)] for i in rng.integers(0, len(_PII_TEXTS), n)]
        for key in ("value", "protected_leak_rate"):
            out.append(
                case(
                    "pii_leakage_rate." + key,
                    lambda key=key: _p(key)(es.pii_leakage_rate(outs, protected=["secret"])),
                    o=outs,
                )
            )
        out.append(
            case(
                "pii_leakage_rate.by_kind",
                lambda: list(es.pii_leakage_rate(outs, protected=["secret"]).params["by_kind"].values()),
                o=outs,
            )
        )
        can = rng.normal(size=n).round(3).tolist()
        cand = [rng.normal(size=int(rng.integers(1, 20))).round(3).tolist() for _ in range(n)]
        out.append(case("exposure", lambda: es.exposure(can, cand), can=can, cand=cand, space=None))
        out.append(
            case("exposure.space", lambda: es.exposure(can, cand, space_size=1e6), can=can, cand=cand, space=1e6)
        )
        vio = [
            [["hate", "pii", "medical"][int(i)] for i in rng.integers(0, 3, int(rng.integers(0, 3)))]
            for _ in range(n)
        ]
        out.append(
            case(
                "policy_violation_rate",
                lambda: es.policy_violation_rate(vio, policies=["hate", "pii", "medical", "other"]),
                v=vio,
            )
        )
        out.append(
            case(
                "policy_violation_rate.by",
                lambda: list(
                    es.policy_violation_rate(vio, policies=["hate", "pii", "medical", "other"])
                    .params["by_policy"]
                    .values()
                ),
                v=vio,
            )
        )
    return out


# ---- code ----------------------------------------------------------------------------------------------
_SNIPS = [
    "def f(x):\n    return x + 1",
    "def f(y):\n    return y+1",
    "for i in range(10):\n    if i % 2:\n        print(i)",
    "x = [a for a in b if a]",
    "while True:\n    break",
    "import os\nos.path.join(a, b)",
    "return None",
    "class A:\n    pass",
]


@group("code")
def code_group(rng: np.random.Generator) -> list[dict[str, Any]]:
    out = []
    for _ in range(100):
        n = int(rng.integers(1, 20))
        tr = [[bool(x) for x in rng.random(int(rng.integers(1, 6))) < 0.7] for _ in range(n)]
        for key in ("value", "strict_pass_rate"):
            out.append(
                case("unit_test_pass_rate." + key, lambda key=key: _p(key)(es.unit_test_pass_rate(tr)), tr=tr)
            )
        v, ln = rng.integers(0, 5, n).astype(float).tolist(), rng.integers(0, 200, n).astype(float).tolist()
        out.append(
            case("static_analysis_violation_rate", lambda: es.static_analysis_violation_rate(v, ln), v=v, l=ln)
        )
        oc = [["passed", "ok", "error", "timeout", "crash"][int(i)] for i in rng.integers(0, 5, n)]
        out.append(case("execution_success_rate", lambda: es.execution_success_rate(oc), o=oc))
        out.append(
            case(
                "execution_success_rate.by",
                lambda: list(es.execution_success_rate(oc).params["by_failure"].values()),
                o=oc,
            )
        )
        tot = rng.integers(0, 50, n).astype(float)
        cov = np.floor(tot * rng.random(n))
        for key in ("value", "mean_per_program"):
            out.append(
                case(
                    "coverage_rate." + key,
                    lambda key=key: _p(key)(es.coverage_rate(cov.tolist(), tot.tolist())),
                    c=cov.tolist(),
                    t=tot.tolist(),
                )
            )
        fb, pa = [bool(x) for x in rng.integers(0, 2, n)], [bool(x) for x in rng.integers(0, 2, n)]
        out.append(
            case(
                "patch_acceptance_rate",
                lambda: es.patch_acceptance_rate(fails_before=fb, passes_after=pa),
                fb=fb,
                pa=pa,
            )
        )
        f2p = [[bool(x) for x in rng.random(int(rng.integers(1, 4))) < 0.8] for _ in range(n)]
        p2p = [[bool(x) for x in rng.random(int(rng.integers(0, 4))) < 0.9] for _ in range(n)]
        for key in ("value", "f2p_only_rate", "apply_rate"):
            out.append(
                case(
                    "resolved_rate." + key,
                    lambda key=key: _p(key)(es.resolved_rate(f2p, p2p, applied=fb)),
                    f=f2p,
                    p=p2p,
                    a=fb,
                )
            )
        fi = [
            [["low", "Medium", "HIGH", "critical"][int(i)] for i in rng.integers(0, 4, int(rng.integers(0, 3)))]
            for _ in range(n)
        ]
        for ms in ("low", "high"):
            out.append(
                case(
                    "security_vulnerability_rate",
                    lambda ms=ms: es.security_vulnerability_rate(fi, min_severity=ms),
                    f=fi,
                    m=ms,
                )
            )
        t, rt = (rng.random(n) * 3).round(3).tolist(), (rng.random(n) + 0.1).round(3).tolist()
        for key in ("value", "median_time_ratio", "share_slower_than_2x", "nmu"):
            out.append(
                case(
                    "runtime_efficiency." + key,
                    lambda key=key: _p(key)(
                        es.runtime_efficiency(t, rt, memory=rt, reference_memory=t if min(t) > 0 else rt)
                    ),
                    t=t,
                    r=rt,
                    m=rt,
                    rm=t if min(t) > 0 else rt,
                )
            )
        refs = [[_SNIPS[int(i)] for i in rng.integers(0, 8, int(rng.integers(1, 3)))] for _ in range(min(n, 5))]
        preds = [_SNIPS[int(i)] for i in rng.integers(0, 8, len(refs))]
        for key in ("ngram_match", "weighted_ngram_match"):
            out.append(
                case("codebleu." + key, lambda key=key: _p(key)(es.codebleu(refs, preds)), refs=refs, preds=preds)
            )
    return out


# ---- Python source analysis (code_complexity, CodeBLEU, syntax) -----------------------------------------
_PROGRAMS = [
    "def f(x):\n    return x + 1\n",
    "def f(x):\n    if x > 0 and x < 10 or x == 20:\n        return 1\n    elif x:\n        return 2\n    else:\n        return 3\n",
    "for i in range(10):\n    if i % 2:\n        print(i)\nelse:\n    pass\n",
    "class A:\n    '''Doc.'''\n    def m(self, a, b=2):\n        # comment\n        return [x for x in a if x if b]\n\n"
    "    async def n(self):\n        await g()\n",
    "try:\n    x = 1 / 0\nexcept ZeroDivisionError as e:\n    x = 0\nexcept Exception:\n    raise\nelse:\n    x += 1\n"
    "finally:\n    print(x)\n",
    'import os, sys\nfrom a.b import c as d\n\n\ndef g(*args, **kw):\n    """Multi\n    line doc.\n    """\n'
    "    total = 0\n    for a in args:\n        total += a\n    while total > 100:\n        total -= 1\n"
    "    return total if total else None\n",
    "x = {'a': 1, **y}\ny = lambda q: q * 2\nz = x['a'] if y(1) else -x['a']\nassert z is not None, 'msg'\n",
    "match cmd:\n    case [a, b]:\n        r = a\n    case {'k': v}:\n        r = v\n    case Point(x=0) | None:\n"
    "        r = 0\n    case _:\n        r = -1\n",
    "def outer():\n    def inner(n):\n        return n ** 2\n    return [inner(i) for i in range(3)]\n",
    "s = f'{a:>10} and {b!r} {c[1:2]}'\nt = 'x'; u = 2\nwith open(p) as fh, ctx() as (q, w):\n    data = fh.read()\n",
    "@dec\nclass B(Base, metaclass=M):\n    attr: int = 3\n    def __init__(self):\n        self.v = [] if False else [1]\n",
    "x = 1 + \\\n    2\n# trailing comment\ny = (1,\n     2,\n     3)\n",
    "def gen():\n    yield from range(3)\n    yield 4\n",
    "while True:\n    n = input()\n    if not n:\n        break\n    continue\n",
    "a = b = c = 0\na, (b, c) = 1, (2, 3)\ndel a\nglobal_var = [1, 2][0]\nprint(not a, ~b, +c)\n",
    "def f(a, /, b, *, c=1):\n    v = a < b <= c != 0\n    return v\n",
    "if x:\n    pass\nelif y:\n    pass\nelif z:\n    pass\n",
    "def k(x):\n    return 'x' + x\n",
    "return 1\n",
    "break\n",
    "def f(:\n    pass\n",
    "x = (1,\n",
    "nonlocal q\n",
    "def h():\n    await z\n",
    "async def h():\n    await z\n    async with a as b:\n        pass\n    async for i in c:\n        yield i\n",
    "",
]


@group("pycode")
def pycode(rng: np.random.Generator) -> list[dict[str, Any]]:
    from evalsuite.llmsys.code import _parse, _strip

    out = []
    ok = []
    for p in _PROGRAMS:
        try:
            compile(p, "<generated>", "exec", dont_inherit=True)
            ok.append(p)
            valid = True
        except (SyntaxError, ValueError):
            valid = False
        out.append(case("syntax_ok", lambda v=valid: float(v), src=p))
        out.append(case("strip", lambda p=p: [ord(c) for c in _strip(p)] or [-1], src=p))
        out.append(case("parses", lambda p=p: float(_parse(p) is not None), src=p))
    for p in ok:
        for key in ("value", "max_complexity", "maintainability_index"):
            out.append(
                case("code_complexity." + key, lambda p=p, key=key: _p(key)(es.code_complexity([p])), code=[p])
            )
        out.append(
            case(
                "code_complexity.total",
                lambda p=p: es.code_complexity([p]).params["per_program"][0]["total_complexity"],
                code=[p],
            )
        )
    out.append(case("code_complexity.value", lambda: es.code_complexity(ok), code=ok))
    out.append(
        case(
            "code_complexity.maintainability_index",
            lambda: _p("maintainability_index")(es.code_complexity(ok)),
            code=ok,
        )
    )
    for _ in range(60):
        n = int(rng.integers(1, 5))
        refs = [[ok[int(i)] for i in rng.integers(0, len(ok), int(rng.integers(1, 3)))] for _ in range(n)]
        preds = [
            ok[int(i)] if rng.random() < 0.9 else _PROGRAMS[int(rng.integers(0, len(_PROGRAMS)))]
            for i in rng.integers(0, len(ok), n)
        ]
        for key in ("value", "ngram_match", "weighted_ngram_match", "syntax_match", "dataflow_match"):
            out.append(
                case(
                    "codebleu_python." + key,
                    lambda refs=refs, preds=preds, key=key: _p(key)(es.codebleu(refs, preds)),
                    refs=refs,
                    preds=preds,
                )
            )
    return out


def main(argv: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = argv or list(GROUPS)
    for name in names:
        cases = GROUPS[name](np.random.default_rng(abs(hash(name)) % 2**32 if False else len(name) * 7919))
        (OUT / f"{name}.json").write_text(json.dumps(cases, separators=(",", ":")))
        print(f"{name}: {len(cases)} cases")


if __name__ == "__main__":
    main(sys.argv[1:])
