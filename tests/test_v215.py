"""2.1.5: rank-based metrics, decision curves and code complexity, each faster with identical results."""

from __future__ import annotations

import numpy as np
import pytest

import evalsuite as es
import evalsuite._native as native
from evalsuite import _stats


def _python(monkeypatch):
    monkeypatch.setattr(native, "core", None)


@pytest.mark.parametrize("method", ["average", "min", "max", "dense", "ordinal"])
def test_native_ranks_equal_numpy(monkeypatch, method):
    if native.core is None:
        pytest.skip("compiled core not built")
    rng = np.random.default_rng(1)
    cases = [
        rng.normal(size=5000),
        np.round(rng.normal(size=3000), 1),
        rng.integers(-5, 5, 4000),
        rng.random(2000) < 0.3,
        rng.integers(0, 100, 1000).astype(np.uint16),
        rng.normal(size=1000).astype(np.float32),
        np.full(800, 2.5),
    ]
    z = np.round(rng.normal(size=1000), 1)
    z[::7], z[::11], z[::13], z[::17] = -0.0, 0.0, np.inf, -np.inf
    cases.append(z)
    for a in cases:
        fast = _stats._rank1(a, method)
        with monkeypatch.context() as m:
            _python(m)
            slow = _stats._rank1(a, method)
        assert np.array_equal(fast, slow), (a.dtype, method)
    with_nan = rng.normal(size=500)
    with_nan[3] = np.nan
    assert _stats._rank1(with_nan, method).shape == (500,)  # NaN: NumPy's path


def test_confidence_auroc_unchanged(monkeypatch):
    rng = np.random.default_rng(2)
    conf = np.round(rng.random(20000), 2)
    correct = rng.random(20000) < conf
    fast = es.confidence_accuracy_correlation(correct, conf)
    with monkeypatch.context() as m:
        _python(m)
        slow = es.confidence_accuracy_correlation(correct, conf)
    assert fast.value == slow.value and dict(fast.params) == dict(slow.params)
    sk = pytest.importorskip("sklearn.metrics")
    assert fast.value == pytest.approx(sk.roc_auc_score(correct, conf), abs=1e-12)


def _sorted_curve(y, p, w, th):
    """The original implementation (one sort, cumulative sums), for comparison."""
    n = w.sum()
    order = np.argsort(p, kind="mergesort")
    ps, wy, w0 = p[order], (w * y)[order], (w * (1 - y))[order]
    below_pos = np.concatenate([[0.0], np.cumsum(wy)])
    below_neg = np.concatenate([[0.0], np.cumsum(w0)])
    k = np.searchsorted(ps, th, side="left")
    tp, fp = below_pos[-1] - below_pos[k], below_neg[-1] - below_neg[k]
    odds = th / (1 - th)
    prev = float(below_pos[-1] / n)
    return tp / n - fp / n * odds, prev - (1 - prev) * odds


@pytest.mark.parametrize("use_core", [True, False])
def test_decision_curve_counts_equal_sorted_sums(monkeypatch, use_core):
    from evalsuite.clinical.metrics import net_benefit_curve

    if not use_core:
        _python(monkeypatch)
    rng = np.random.default_rng(3)
    for i in range(60):
        n = int(rng.choice([500, 5000, 200_000]))
        y = (rng.random(n) < 0.3).astype(np.float64)
        p = rng.random(n)
        if i % 2:
            p = np.round(p, 2)
        th = np.linspace(0.01, 0.99, 99) if i % 3 else np.unique(np.round(rng.random(30) * 0.98 + 0.01, 2))
        w = np.ones(n)
        got = net_benefit_curve(y, p, w, th)
        want = _sorted_curve(y, p, w, th)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])


def test_code_complexity_cache_and_fast_paths():
    from evalsuite.llmsys.code import _analyse, _one_line_tokens

    progs = ["def f(x):\n    if x:\n        return 1\n    return 2\n", 'x = """a\nb"""\n# c\ny = 1; z = 2\n']
    _analyse.cache_clear()
    _one_line_tokens.cache_clear()
    a = es.code_complexity(progs * 50)
    b = es.code_complexity(progs * 50)
    assert a.value == b.value and a.params["per_program"] == b.params["per_program"]
    assert _analyse.cache_info().misses == 2
    import sys

    progs2 = ["try:\n    pass\nexcept A:\n    pass\nelse:\n    pass\n"]
    if sys.version_info >= (3, 10):
        progs2.append("match x:\n    case 1:\n        pass\n    case _:\n        pass\n")
    r = es.code_complexity(progs2)
    assert all(p["total_complexity"] >= 1 for p in r.params["per_program"])
    radon = pytest.importorskip("radon.complexity")
    src = "def g(a, b):\n    for i in a:\n        if i and b or not i:\n            assert i\n    return [x for x in a if x]\n"
    assert (
        es.code_complexity([src]).params["per_program"][0]["functions"]["g"] == radon.cc_visit(src)[0].complexity
    )
    with pytest.raises(es.InputValidationError, match="code\\[1\\]"):
        es.code_complexity(["x = 1", "def ("])


def test_isotonic_core_equals_numpy(monkeypatch):
    rng = np.random.default_rng(4)
    for i in range(40):
        n = int(rng.choice([80, 2000, 20000]))
        p = rng.random(n) if i % 2 else np.round(rng.random(n), 2)
        y = (rng.random(n) < p).astype(int)
        w = None if i % 3 else rng.random(n) + 0.1
        q = np.concatenate([rng.random(500), [0.0, 1.0, -0.0]])
        fast = es.recalibrate(y, p, method="isotonic", sample_weight=w)
        a, b = fast(p), fast(q)
        with monkeypatch.context() as m:
            _python(m)
            slow = es.recalibrate(y, p, method="isotonic", sample_weight=w)
            assert np.array_equal(a, slow(p)) and np.array_equal(b, slow(q))
