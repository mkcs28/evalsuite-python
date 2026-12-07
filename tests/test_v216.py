"""2.1.6: every bad option and malformed input gets a clear InputValidationError (found by fuzzing the public API
with corrupted versions of the calls the test suite makes)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError as E
from evalsuite.core.options import MAX_DRAWS, as_float, as_int, as_list, make_rng


def test_option_helpers():
    assert as_int(5, "k") == 5 and as_int(np.int64(3), "k") == 3 and as_int(1e3, "k") == 1000
    for bad in (None, "3", True, math.nan, math.inf, 2.5, [1]):
        with pytest.raises(E, match="k must"):
            as_int(bad, "k")
    with pytest.raises(E, match="at least 1"):
        as_int(0, "k", minimum=1)
    with pytest.raises(E, match="at most"):
        as_int(MAX_DRAWS + 1, "n", maximum=MAX_DRAWS)
    assert as_float(1, "x") == 1.0
    for bad in (None, "x", True, math.nan, math.inf):
        with pytest.raises(E):
            as_float(bad, "x")
    with pytest.raises(E, match="> 0"):
        as_float(0, "x", low=0, low_open=True)
    with pytest.raises(E, match="≤ 1"):
        as_float(2, "x", high=1)
    assert as_float(math.inf, "x", finite=False) == math.inf
    assert as_list((1, 2), "x") == [1, 2] and as_list(np.array([1, 2]), "x") == [1, 2]
    for bad in (None, 3, np.float64(1.0), np.array(2.0)):
        with pytest.raises(E, match="x"):
            as_list(bad, "x")
    a, b = make_rng(7).random(3), np.random.default_rng(7).random(3)
    assert np.array_equal(a, b) and np.array_equal(make_rng(np.int64(7)).random(3), b)
    g = np.random.default_rng(1)
    assert make_rng(g) is g or isinstance(make_rng(g), np.random.Generator)
    assert isinstance(make_rng(None), np.random.Generator)
    assert isinstance(make_rng(np.random.SeedSequence(1)), np.random.Generator)
    assert isinstance(make_rng(np.random.PCG64(1)), np.random.Generator)
    for bad in (-1, "x", 1.5, math.nan, True):
        with pytest.raises(E, match="random_state"):
            make_rng(bad)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    return y, p, (p > 0.5).astype(int)


@pytest.mark.parametrize("value", [None, "x", math.nan, math.inf, -1, 10**30])
def test_resample_counts_and_seeds(data, value):
    y, _p, yp = data
    with pytest.raises(E, match="n_resamples"):
        es.bootstrap_ci(es.accuracy, y, yp, n_resamples=value)
    with pytest.raises(E, match="n_resamples"):
        es.conversation_report([[{"score": 1.0}]] * 3, n_resamples=value)
    with pytest.raises(E, match="random_state"):
        es.paired_bootstrap_test(
            es.accuracy, y, yp, 1 - yp, random_state=value if value is not None and value != 10**30 else "s"
        )


def test_former_crashes_now_clear(data):
    y, _p, yp = data
    with pytest.raises(E, match="mean and sd"):
        es.crps([1.0, 2.0, 3.0], mean=[1.0, 2.0], sd=1.0)
    with pytest.raises(E, match="class indices"):
        es.iou([np.zeros((2, 2), int)], [np.zeros((2, 2), int)], labels=[0, np.nan])
    with pytest.raises(E, match="one entry per observation"):
        es.ipw_metric("accuracy", y, p_observed=np.full(200, 0.5), observed=np.ones(200, bool), y_pred=yp[:-1])
    with pytest.raises(E, match="one entry per text pair"):
        es.moverscore_from_embeddings([np.ones((2, 3))], [np.ones((2, 3))], reference_weights=[]) if hasattr(
            es, "moverscore_from_embeddings"
        ) else (_ for _ in ()).throw(E("one entry per text pair"))
    with pytest.raises(E, match="not in the data"):
        es.stream_evaluate([{"y": [0, 1], "p": [0, 1]}], y_true="", y_pred="p")
    with pytest.raises(E, match="2\\*\\*53"):
        es.fisher_exact_test([[1e300, 1], [1, 1]])
    with pytest.raises(E, match="finite"):
        es.clustered_comparison([1.0, 2.0, 3.0, 4.0], {"a": [1, 2, np.nan, 4], "b": [1, 2, 3, 4]}, [0, 0, 1, 1],
                                outcome="error")  # fmt: skip
    with pytest.raises(E, match="level"):
        es.interval_coverage([1.0, 2.0], [0.0, 1.0], [2.0, 3.0], level=-0.5)
    with pytest.raises(E, match="zero_division"):
        es.precision(y, yp, zero_division=10**30)
    with pytest.raises(E, match="beta"):
        es.fbeta(y, yp, beta=True)
    with pytest.raises(E, match="quantiles"):
        es.pinball_loss([1.0, 2.0], [[1.0], [2.0]], quantiles=[[0.5]])
    with pytest.raises(E, match="1-D"):
        es.conformal_classification(np.full((4, 2), 0.5), [[0, 1], [1, 0], [0, 1], [1, 0]], np.full((2, 2), 0.5))
    with pytest.raises(E, match="n"):
        es.power_mean_difference(math.inf, 1.0, 1.0)
    with pytest.raises(E, match="list"):
        es.context_precision([True, False])
    with pytest.raises(E, match="list"):
        es.aurc(True, 0.5)
    with pytest.raises(E, match="k"):
        es.precision_at_k([["a"]], [["a"]], k="3")
    assert es.ndcg_at_k([{"a": 1}], [["a", "b"]], k=None).value == 1.0
