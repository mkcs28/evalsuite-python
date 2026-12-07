"""2.1.9: batched bootstrap for regression, kappa and probability metrics; did-you-mean hints; picklable results."""
# ruff: noqa: S301 - pickling our own results in-process

import copy
import pickle
import warnings

import numpy as np
import pytest

import evalsuite as es
from evalsuite.core.frozen import FrozenMapping
from evalsuite.stats import _resolve
from evalsuite.stats.results import ConfidenceInterval

rng = np.random.default_rng(19)
N = 150
YR = rng.normal(size=N)
PR = YR + rng.normal(size=N)
YB = rng.integers(0, 2, N)
PB = np.clip(YB * 0.5 + rng.random(N) * 0.5, 0.01, 0.99)
YK = rng.integers(0, 3, N)
PK = np.where(rng.random(N) < 0.6, YK, rng.integers(0, 3, N))


def _both(fn, attr):
    real = getattr(_resolve.MetricCall, attr)
    a = fn()
    setattr(_resolve.MetricCall, attr, lambda self, x: None)
    try:
        b = fn()
    finally:
        setattr(_resolve.MetricCall, attr, real)
    return repr(a), repr(b)


@pytest.mark.parametrize("name", ["mae", "mse", "rmse", "mean_bias_error", "max_error", "r2"])
@pytest.mark.parametrize("clusters", [None, np.arange(N) // 5])
def test_batched_regression_bootstrap_is_identical(name, clusters):
    a, b = _both(
        lambda: es.bootstrap_ci(name, YR, PR, n_resamples=100, random_state=1, clusters=clusters), "batch_values"
    )
    assert a == b


def test_batched_regression_r2_constant_target_and_declines():
    y = np.full(N, 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = _both(
            lambda: _try(lambda: es.bootstrap_ci("r2", y, PR, n_resamples=100, random_state=1)), "batch_values"
        )
    assert a == b
    call = _resolve.MetricCall(es.mae, YR, PR, None, np.ones(N), {})
    assert call.batch_values(np.zeros((2, N), dtype=np.int64)) is None  # weighted: not batched
    call = _resolve.MetricCall(es.mape, YR, PR, None, None, {})
    assert call.batch_values(np.zeros((2, N), dtype=np.int64)) is None  # not a batched metric
    bad = YR.copy()
    bad[0] = np.inf
    assert _resolve.MetricCall(es.mae, bad, PR, None, None, {}).batch_values(np.zeros((2, N), np.int64)) is None


def _try(fn):
    try:
        return fn()
    except Exception as e:
        return type(e).__name__ + str(e)


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_batched_kappa_bootstrap_is_identical(weights):
    a, b = _both(
        lambda: es.bootstrap_ci("cohen_kappa", YK, PK, n_resamples=100, random_state=2, weights=weights),
        "batch_from_counts",
    )
    assert a == b


@pytest.mark.parametrize("name", ["log_loss", "brier_score"])
@pytest.mark.parametrize("multiclass", [False, True])
def test_batched_probability_bootstrap_is_identical(name, multiclass):
    y, p = (YK, rng.dirichlet(np.ones(3), N)) if multiclass else (YB, PB)
    a, b = _both(lambda: es.bootstrap_ci(name, y, y_prob=p, n_resamples=100, random_state=3), "batch_values")
    assert a == b


@pytest.mark.parametrize(
    ("call", "hint"),
    [
        (lambda: es.f1([0, 1], [0, 1], average="marco"), "'macro'"),
        (lambda: es.bootstrap_ci("f1", [0, 1] * 5, [0, 1] * 5, method="bcaa"), "'bca'"),
        (lambda: es.cohen_kappa([0, 1], [0, 1], weights="linar"), "'linear'"),
        (lambda: es.proportion_ci(1, 5, method="wilsn"), "'wilson'"),
    ],
)
def test_did_you_mean(call, hint):
    with pytest.raises(es.EvalSuiteError, match=f"Did you mean {hint}"):
        call()


def test_no_hint_when_nothing_is_close():
    with pytest.raises(es.InputValidationError) as err:
        es.krippendorff_alpha([[1, 2], [1, 2]], level="zzz")
    assert "Did you mean" not in str(err.value)


def test_results_pickle_copy_and_json_round_trip():
    objs = [
        es.f1([0, 1, 1, 0], [0, 1, 0, 0]),
        es.f1([0, 1, 2], [0, 1, 1], average=None),
        es.bootstrap_ci("f1", [0, 1] * 20, [0, 1, 1, 0] * 10, random_state=0),
        es.evaluate([0, 1] * 20, [0, 1, 1, 0] * 10),
        es.mann_whitney_test([1, 2, 3, 4], [2, 3, 4, 5, 6]),
    ]
    for o in objs:
        assert repr(pickle.loads(pickle.dumps(o))) == repr(o) == repr(copy.deepcopy(o))
    for o in objs[:2]:
        back = type(o).from_json(o.to_json())
        assert back.to_json() == o.to_json() and repr(back) == repr(o)
    ci = objs[2]
    assert ConfidenceInterval.from_json(ci.to_json()).to_json() == ci.to_json()
    nan = es.MetricResult.from_dict({"metric": "x", "value": None})
    assert np.isnan(nan.value)


def test_frozen_mapping():
    m = FrozenMapping({"a": 1})
    assert m == {"a": 1} and "a" in m and len(m) == 1 and m.copy() == {"a": 1}
    assert repr(m) == "mappingproxy({'a': 1})"
    with pytest.raises(TypeError):
        m["b"] = 2  # type: ignore[index]
    with pytest.raises(AttributeError):
        m.x = 1  # type: ignore[attr-defined]
    assert pickle.loads(pickle.dumps(m)) == m
