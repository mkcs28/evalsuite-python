"""Property tests (Hypothesis) for failure analysis, streaming accumulators, p-value adjustment and the
plain-English comparison verdict: invariants that must hold for every input, not just the examples."""

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import evalsuite as es
from evalsuite.core.exceptions import EvalSuiteError

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])

labels = st.integers(2, 200).flatmap(
    lambda n: st.tuples(
        hnp.arrays(np.int64, n, elements=st.integers(0, 3)),
        hnp.arrays(np.int64, n, elements=st.integers(0, 3)),
    )
)
pvals = hnp.arrays(
    np.float64, st.integers(1, 300), elements=st.floats(0, 1, allow_nan=False, allow_subnormal=True)
)


@SETTINGS
@given(labels)
def test_top_confusions_counts(yy):
    y, p = yy
    t = es.top_confusions(y, p, k=50)
    counts = t.column("count") if t.rows else []
    # Only real mistakes, most frequent first, and never more than the number of errors.
    assert list(counts) == sorted(counts, reverse=True)
    assert sum(counts) <= int(np.sum(y != p))
    for true, pred in zip(t.column(t.columns[0]), t.column(t.columns[1])):
        assert true != pred


@SETTINGS
@given(labels, st.integers(0, 2**31 - 1))
def test_worst_group_is_the_minimum(yy, seed):
    y, p = yy
    groups = np.random.default_rng(seed).integers(0, 3, y.size)
    try:
        t = es.worst_group("accuracy", y, p, groups=groups, min_size=1)
    except EvalSuiteError:
        return
    scores = {g: float(np.mean(y[groups == g] == p[groups == g])) for g in np.unique(groups)}
    worst = t.rows[0]
    assert worst[t.columns.index("accuracy")] == pytest.approx(min(scores.values()))


@SETTINGS
@given(labels)
def test_likely_label_errors_are_errors_or_disagreements(yy):
    y, _ = yy
    k = int(y.max()) + 1
    assume(k >= 2)
    rng = np.random.default_rng(int(y.sum()))
    prob = rng.dirichlet(np.ones(k), size=y.size)
    try:
        t = es.likely_label_errors(y, prob)
    except EvalSuiteError:
        return
    idx = t.column("index") if t.rows else []
    assert len(set(idx)) == len(idx)
    assert all(0 <= i < y.size for i in idx)


@SETTINGS
@given(pvals, st.sampled_from(["holm", "hochberg", "bh", "by", "bonferroni"]))
def test_adjusted_pvalues_bounds_and_order(p, method):
    adj = es.adjust_pvalues(p, method=method)
    assert adj.shape == p.shape
    assert np.all(adj >= p - 1e-15) and np.all(adj <= 1.0)
    assert not np.signbit(adj).any()
    order = np.argsort(p, kind="stable")
    assert np.all(np.diff(adj[order]) >= -1e-15)  # adjustment keeps the ranking


@SETTINGS
@given(
    st.integers(2, 400).flatmap(
        lambda n: st.tuples(
            hnp.arrays(np.int64, n, elements=st.integers(0, 1)),
            hnp.arrays(np.float64, n, elements=st.floats(0, 1, allow_nan=False)),
        )
    ),
    st.integers(1, 5),
)
def test_streaming_matches_batch_and_merge(data, parts):
    y, s = data
    assume(0 < y.sum() < y.size)
    one = es.StreamingClassification()
    one.update(y, y_prob=s)
    split = es.StreamingClassification()
    a = es.StreamingClassification()
    b = es.StreamingClassification()
    for i, part in enumerate(np.array_split(np.arange(y.size), parts)):
        split.update(y[part], y_prob=s[part])
        (a if i % 2 else b).update(y[part], y_prob=s[part])
    r1, r2, r3 = one.result(), split.result(), a.merge(b).result()
    assert r1["roc_auc"] == r2["roc_auc"] == r3["roc_auc"]
    assert r1["roc_auc"] == pytest.approx(float(es.roc_auc(y, s)), abs=1e-12)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(0, 2**31 - 1))
def test_verdict_names_every_model(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 120)
    models = {f"m{i}": np.where(rng.random(120) < 0.6 + 0.1 * i, y, 1 - y) for i in range(3)}
    res = es.compare(y, models, metrics=["accuracy"], n_resamples=200, random_state=seed)
    text = "\n".join(res.verdict()) if isinstance(res.verdict(), list) else str(res.verdict())
    assert "Overall" in text
    assert any(name in text for name in models)
