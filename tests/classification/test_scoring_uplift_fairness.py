"""Score-based, uplift and group-fairness metrics against their reference libraries, plus threshold tuning."""

import warnings

import numpy as np
import pytest

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError, MetricInputError

skm = pytest.importorskip("sklearn.metrics")


def _data(seed, n=300):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    y[:2] = [0, 1]
    s = rng.normal(size=n) + y * rng.random()
    if seed % 3 == 0:
        s = np.round(s, 1)
    return rng, y, s


@pytest.mark.parametrize("seed", range(12))
def test_operating_points_match_sklearn(seed):
    _, y, s = _data(seed)
    fpr, tpr, _ = skm.roc_curve(y, s, drop_intermediate=False)
    for t in (0.5, 0.95, 1.0):
        assert float(es.fpr_at_tpr(y, s, tpr=t)) == float(fpr[np.searchsorted(tpr, t, side="left")])
    p, r, _ = skm.precision_recall_curve(y, s)
    for target in (0.3, 0.9, 1.0):
        assert float(es.precision_at_recall(y, s, recall=target)) == float(p[r >= target].max())
        ok = p >= target
        assert float(es.recall_at_precision(y, s, precision=target)) == (float(r[ok].max()) if ok.any() else 0.0)
    assert float(es.gini(y, s)) == pytest.approx(2 * skm.roc_auc_score(y, s) - 1, abs=1e-14)


@pytest.mark.parametrize("seed", range(8))
def test_ks_matches_scipy(seed):
    stats = pytest.importorskip("scipy.stats")
    _, y, s = _data(seed)
    assert float(es.ks_statistic(y, s)) == pytest.approx(stats.ks_2samp(s[y == 1], s[y == 0]).statistic, abs=1e-14)


def test_lift_and_validation():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    s = np.arange(10)[::-1].astype(float)
    r = es.lift_at_k(y, s, k=0.2)
    assert float(r) == pytest.approx(1 / 0.3) and r.params["top"] == 2
    assert float(es.lift_at_k(y, s, k=5)) == pytest.approx((3 / 5) / 0.3)
    for bad in (0, 1.5, 11, "x", True, 0.01):
        with pytest.raises(InputValidationError):
            es.lift_at_k(y, s, k=bad)
    with pytest.raises(MetricInputError):
        es.lift_at_k(np.zeros(4), s[:4], k=2)
    with pytest.raises(MetricInputError):
        es.ks_statistic(np.ones(4), s[:4])
    with pytest.raises(InputValidationError):
        es.fpr_at_tpr(y, s, tpr=1.5)
    with pytest.raises(InputValidationError):
        es.gini([0, 1, 2], [0.1, 0.2, 0.3])
    with pytest.raises(InputValidationError):
        es.gini([], [])
    assert float(es.recall_at_precision([0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2], precision=0.99)) == 0.0
    with pytest.raises(MetricInputError):
        es.precision_at_recall([0, 0], [0.1, 0.2])
    with pytest.raises(MetricInputError):
        es.recall_at_precision([0, 0], [0.1, 0.2])
    assert es.ks_statistic(["no", "yes", "no", "yes"], [0.1, 0.9, 0.2, 0.8], pos_label="yes").value == 1.0
    w = np.ones(10)
    assert float(es.gini(y, s, sample_weight=w)) == float(es.gini(y, s))


@pytest.mark.parametrize("seed", range(10))
def test_uplift_matches_sklift(seed):
    sk = pytest.importorskip("sklift.metrics")
    rng, y, _ = _data(seed)
    t = rng.integers(0, 2, y.size)
    u = np.round(rng.normal(size=y.size), 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert float(es.qini_auc(y, u, t)) == float(sk.qini_auc_score(y, u, t))
        assert float(es.uplift_auc(y, u, t)) == float(sk.uplift_auc_score(y, u, t))
        for strategy in ("overall", "by_group"):
            assert float(es.uplift_at_k(y, u, t, k=0.3, strategy=strategy)) == float(
                sk.uplift_at_k(y, u, t, strategy=strategy, k=0.3)
            )
        assert float(es.uplift_at_k(y, u, t, k=40, strategy="by_group")) == float(
            sk.uplift_at_k(y, u, t, strategy="by_group", k=40)
        )
        try:
            ref = float(sk.qini_auc_score(y, u, t, negative_effect=False))
        except ValueError:
            with pytest.raises(MetricInputError):
                es.qini_auc(y, u, t, negative_effect=False)
        else:
            assert float(es.qini_auc(y, u, t, negative_effect=False)) == pytest.approx(ref, abs=1e-14)
    x, v = es.qini_curve(y, u, t)
    assert x[0] == 0 and v[0] == 0 and x[-1] == y.size
    x, v = es.uplift_curve(y, u, t)
    assert x[-1] == y.size


def test_uplift_validation():
    y, u, t = [0, 1, 1, 0], [0.1, 0.2, 0.3, 0.4], [1, 1, 0, 0]
    with pytest.raises(InputValidationError):
        es.qini_auc(y, u, [1, 1, 1, 2])
    with pytest.raises(MetricInputError):
        es.qini_auc(y, u, [1, 1, 1, 1])
    with pytest.raises(InputValidationError):
        es.qini_auc(y, u, t, negative_effect="yes")
    with pytest.raises(InputValidationError):
        es.uplift_at_k(y, u, t, strategy="x")
    for bad in (0, 4, 1.0, "a"):
        with pytest.raises(InputValidationError):
            es.uplift_at_k(y, u, t, k=bad)
    with pytest.raises(MetricInputError):
        es.uplift_at_k(y, [0.4, 0.3, 0.2, 0.1], t, k=2)  # top 2 are all treated
    with pytest.raises(MetricInputError):
        es.uplift_at_k(y, u, t, k=0.1, strategy="by_group")
    with pytest.raises(InputValidationError):
        es.uplift_at_k([0, 1, 1, 0, 1], [1, 2, 3, 4, 5], [1, 0, 0, 0, 0], k=2, strategy="by_group")
    with pytest.raises(InputValidationError):
        es.qini_auc([], [], [])


FAIR = [
    "demographic_parity_difference",
    "demographic_parity_ratio",
    "equalized_odds_difference",
    "equalized_odds_ratio",
    "equal_opportunity_difference",
    "equal_opportunity_ratio",
]


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("name", FAIR)
def test_fairness_matches_fairlearn(seed, name):
    fl = pytest.importorskip("fairlearn.metrics")
    rng, y, _ = _data(seed, 200)
    yp = rng.integers(0, 2, y.size)
    g = rng.choice(["a", "b", "c"], y.size)
    w = rng.random(y.size) if seed % 2 else None
    for method in ("between_groups", "to_overall"):
        for agg in ("worst_case", "mean") if "odds" in name else (None,):
            kw = {"sensitive_features": g, "method": method, "sample_weight": w}
            if agg:
                kw["agg"] = agg
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = float(getattr(fl, name)(y, yp, **kw))
            assert float(getattr(es, name)(y, yp, **kw)) == pytest.approx(ref, abs=1e-14)


def test_fairness_edges():
    y = np.array([1, 0, 1, 0])
    p = np.array([0, 0, 0, 0])
    g = np.array(["a", "a", "b", "b"])
    assert float(es.demographic_parity_ratio(y, p, sensitive_features=g)) == 1.0  # nobody selected: equal
    assert float(es.demographic_parity_ratio(y, p, sensitive_features=g, method="to_overall")) == 1.0
    two = np.array([["a", "x"], ["a", "y"], ["b", "x"], ["b", "y"]])
    r = es.demographic_parity_difference(y, np.array([1, 0, 0, 0]), sensitive_features=two)
    assert r.params["groups"] == 4 and float(r) == 1.0
    assert float(es.demographic_parity_ratio(y, np.array([1, 0, 0, 0]), sensitive_features=g)) == 0.0
    with pytest.raises(InputValidationError):
        es.demographic_parity_difference(y, p, sensitive_features=g, method="x")
    with pytest.raises(InputValidationError):
        es.equalized_odds_difference(y, p, sensitive_features=g, agg="x")
    with pytest.raises(InputValidationError):
        es.equalized_odds_difference([], [], sensitive_features=[])


def test_tune_threshold_objectives():
    _, y, s = _data(1, 400)
    r = es.tune_threshold(y, s)
    best = max((skm.f1_score(y, (s >= t).astype(int)), t) for t in np.unique(s))
    assert r.value == pytest.approx(best[0], abs=1e-12) and r.threshold == best[1]
    yj = es.tune_threshold(y, s, objective="youden")
    fpr, tpr, _ = skm.roc_curve(y, s, drop_intermediate=False)
    assert yj.value == pytest.approx(float(np.max(tpr - fpr)), abs=1e-12)
    acc = es.tune_threshold(y, s, objective="accuracy")
    assert acc.value == pytest.approx(max(skm.accuracy_score(y, s >= t) for t in np.unique(s)), abs=1e-12)
    cost = es.tune_threshold(y, s, objective="cost", cost_fn=5)
    brute = min(int(((s >= t) & (y == 0)).sum()) + 5 * int(((s < t) & (y == 1)).sum()) for t in np.unique(s))
    assert cost.value == brute
    pr = es.tune_threshold(y, s, objective="precision", min_recall=0.9, n_resamples=50, random_state=0)
    assert pr.recall >= 0.9 and pr.low <= pr.high
    rc = es.tune_threshold(y, s, objective="recall", min_precision=0.6)
    assert rc.precision >= 0.6
    assert "Threshold" in repr(rc) and "<p>" in rc.to_html() and rc.to_dict()["objective"] == "recall"
    assert es.tune_threshold(y, s, n_resamples=20, random_state=1).to_json()


def test_tune_threshold_validation():
    y, s = [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]
    for kw in (
        {"objective": "x"},
        {"objective": "precision"},
        {"objective": "recall"},
        {"objective": "recall", "min_precision": 2},
        {"cost_fp": -1},
        {"level": 1.5},
    ):
        with pytest.raises(InputValidationError):
            es.tune_threshold(y, s, **kw)
    with pytest.raises(MetricInputError):
        es.tune_threshold([1, 1], [0.1, 0.2])
    with pytest.raises(MetricInputError):
        es.tune_threshold([0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2], objective="recall", min_precision=1.0)
    # bootstrap resamples with one class are skipped, not fatal
    r = es.tune_threshold([0, 1, 1, 1, 1, 1], [0.1, 0.9, 0.8, 0.7, 0.6, 0.5], n_resamples=30, random_state=0)
    assert r.threshold <= 0.9
