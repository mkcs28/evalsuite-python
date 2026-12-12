"""The automatic engine choice (``evalsuite._fast``): plain lists go to the compiled core without NumPy, and the
result is the same object, value (bit for bit), parameters and warnings as the full implementation."""

import importlib
import inspect
import random
import subprocess
import sys
import warnings

import numpy as np
import pytest

import evalsuite as es
from evalsuite import _fast

NAMES = sorted(_fast.FAST)


def _real(name):
    return getattr(importlib.import_module(_fast.FAST[name]), name)


def _same(name, *args, **kw):
    fast, real = getattr(es, name), _real(name)
    with warnings.catch_warnings(record=True) as w1:
        warnings.simplefilter("always")
        try:
            a = fast(*args, **kw)
        except Exception as e:
            a = type(e)
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        try:
            b = real(*args, **kw)
        except Exception as e:
            b = type(e)
    if isinstance(a, type) or isinstance(b, type):
        assert a is b, (name, args, kw)
    else:
        assert type(a) is type(b) and repr(a) == repr(b) and dict(a.params) == dict(b.params)
        assert np.float64(a.value).tobytes() == np.float64(b.value).tobytes(), (name, args, a.value, b.value)
        assert a.metric == b.metric and a.name == b.name and a.labels == b.labels
    assert [str(x.message) for x in w1] == [str(x.message) for x in w2]


@pytest.mark.parametrize("name", NAMES)
def test_signature_and_doc_match_the_full_implementation(name):
    fast, real = getattr(es, name), _real(name)
    assert fast is not real  # the dispatcher
    assert inspect.signature(fast) == inspect.signature(real)
    assert fast.__doc__ == real.__doc__ and fast.__name__ == real.__name__ == name


@pytest.mark.parametrize("seed", range(150))
def test_random_lists_match(seed):
    rng = random.Random(seed)  # noqa: S311 - test data
    n = rng.randint(1, 40)
    y = [rng.randint(0, 1) for _ in range(n)]
    p = [rng.randint(0, 1) if rng.random() < 0.5 else t for t in y]
    for name in ("accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy", "mcc"):
        _same(name, y, p)
        _same(name, tuple(y), tuple(p))
    probs = [rng.random() for _ in range(n)]
    if seed % 5 == 0:
        probs = [rng.choice((0, 1, 0.5, 1.0, 0.0)) for _ in range(n)]
    _same("brier_score", y, probs)
    scale = 10.0 ** rng.randint(-5, 5)
    yt = [rng.gauss(0, 1) * scale for _ in range(n)]
    yp = [v + rng.gauss(0, 1) * scale for v in yt]
    if seed % 4 == 0:
        yt = [round(v) for v in yt]
    for name in ("mae", "mse", "rmse", "r2"):
        _same(name, yt, yp)


@pytest.mark.parametrize(
    ("name", "args", "kw"),
    [
        ("f1", ([0, 0, 0], [0, 0, 0]), {}),  # one class: not binary
        ("precision", ([0, 1, 1], [0, 0, 0]), {}),  # nothing predicted positive: warns
        ("recall", ([1, 1], [1, 0]), {}),
        ("f1", ([0, 1, 2], [0, 1, 1]), {}),  # three classes
        ("f1", ([True, False], [True, True]), {}),  # bools are not 0/1 ints
        ("f1", (["a", "b"], ["a", "a"]), {}),
        ("f1", ([0, 1, 1], [0, 1, 0]), {"average": "macro"}),
        ("f1", ([0, 1, 1], [0, 1, 0]), {"pos_label": 0}),
        ("f1", ([0, 1, 1], [0, 1, 0]), {"sample_weight": [1, 2, 3]}),
        ("f1", ([0, 1, 1], [0, 1, 0]), {"zero_division": 0}),
        ("f1", ([0, 1], [0, 1, 1]), {}),  # lengths differ: the full path's error
        ("accuracy", ([], []), {}),
        ("accuracy", ([0, 1, 1], [1, 1, 0]), {"sample_weight": [1, 1, 2]}),
        ("accuracy", (np.array([0, 1]), [0, 1]), {}),
        ("mae", ([1.0, float("nan")], [1.0, 2.0]), {}),
        ("mae", ([1e308, -1e308], [-1e308, 1e308]), {}),
        ("rmse", ([1e200, 0.0], [-1e200, 0.0]), {}),  # overflow: rescaled by the full path
        ("r2", ([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]), {}),  # constant y_true: warns
        ("r2", ([1.0, 2.0], [1.0, 2.0]), {"multioutput": "raw_values"}),
        ("mse", ([[1.0, 2.0]], [[1.0, 3.0]]), {}),  # 2-D
        ("mse", ([1, 2, 3], [1, 2, 4]), {"sample_weight": [1, 1, 2]}),
        ("mse", ([True, False], [1.0, 0.0]), {}),
        ("mse", ([1, 2], ["1", "2"]), {}),
        ("mae", ([10**20, 1, 0], [1, 0.0, 1]), {}),  # beyond int64: NumPy rejects it (found by fuzzing)
        ("mae", ([2**63 - 1, -(2**63)], [0, 0]), {}),
        ("mae", ([2**53 + 1, 0.5], [0, 0]), {}),
        ("f1", ([0, 1, 10**20], [0, 1, 1]), {}),
        ("rmse", ((1.0, -0.0), (0.0, 0.0)), {}),
        ("mcc", ([0, 1, 1], [1, 1, 1]), {}),  # constant prediction: warns
        ("mcc", ([0, 1], [0, 1]), {"zero_division": 0}),
        ("mcc", ([0, 1, 2], [0, 1, 1]), {}),
        ("mcc", ([1, 1], [0, 1]), {}),
        ("balanced_accuracy", ([0, 1, 1], [0, 1, 0]), {"adjusted": True}),
        ("balanced_accuracy", ([0, 0], [0, 1]), {}),
        ("balanced_accuracy", ([0, 1], [0, 1]), {"sample_weight": [1, 2]}),
        ("brier_score", ([0, 1], [0.2, 1.5]), {}),  # not a probability: the full path's error
        ("brier_score", ([0, 1], [-0.1, 0.5]), {}),
        ("brier_score", ([1, 1], [0.2, 0.5]), {}),
        ("brier_score", ([0, 1, 2], [0.2, 0.5, 0.1]), {}),
        ("brier_score", ([0, 1], [0.2, float("nan")]), {}),
        ("brier_score", ([0, 1], [True, 0.5]), {}),
        ("brier_score", ([0, 1], [0.2, 0.5]), {"pos_label": 0}),
        ("brier_score", ([0, 1], [0.2, 0.5, 0.3]), {}),
        ("brier_score", ([0, 1], [[0.8, 0.2], [0.5, 0.5]]), {}),
        ("brier_score", ([0, 1], [0.2, 0.5]), {"sample_weight": [1, 3]}),
    ],
)
def test_edge_cases_fall_back_identically(name, args, kw):
    _same(name, *args, **kw)


def test_plain_lists_do_not_load_numpy():
    code = (
        "import sys, evalsuite as es\n"
        "es.f1([0, 1, 1], [0, 1, 0]); es.accuracy((0, 1), (0, 1)); es.rmse([1.0, 2.0], [1.5, 2.0])\n"
        "es.mcc([0, 1, 1], [0, 1, 0]); es.balanced_accuracy([0, 1], [0, 0]); es.brier_score([0, 1], [0.2, 0.9])\n"
        "print('numpy' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    expected = "False" if _fast.core is not None else "True"
    assert out.stdout.strip() == expected


def test_metric_lookups_still_work():
    assert es.bootstrap_ci(es.f1, [0, 1, 1, 0] * 10, [0, 1, 0, 0] * 10, n_resamples=200, random_state=0).estimate
    assert (
        float(
            es.compare(
                [0, 1, 1, 0] * 10,
                {"a": [0, 1, 0, 0] * 10},
                metrics=["f1"],
                n_resamples=200,
                random_state=0,
                _allow_single=True,
            ).estimates[0]["estimate"]
        )
        > 0
    )
