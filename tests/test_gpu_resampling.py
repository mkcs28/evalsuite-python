"""resampling="gpu": draws and counts on the GPU library (PyTorch, CuPy or JAX). Tested through JAX on the CPU
(the same code path) and a NumPy stand-in for CuPy: given the draws, the counts and so the values are exact."""

import numpy as np
import pytest

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError
from evalsuite.stats import gpu


class _Host(np.ndarray):
    def get(self):
        return np.asarray(self)


class _FakeCupy:
    """NumPy standing in for CuPy: the CuPy branch of the backend, run on the CPU."""

    random = type("R", (), {"default_rng": staticmethod(np.random.default_rng)})

    @staticmethod
    def asarray(a):
        return np.asarray(a)

    @staticmethod
    def arange(n):
        return np.arange(n)

    @staticmethod
    def bincount(x, minlength):
        return np.bincount(x, minlength=minlength).view(_Host)

    @staticmethod
    def concatenate(parts, axis):
        return np.concatenate(parts, axis=axis)


def _data(seed=0, n=600, k=3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    return y, {"a": np.where(rng.random(n) < 0.8, y, (y + 1) % k), "b": np.where(rng.random(n) < 0.6, y, 0)}


def test_fake_cupy_values_equal_the_metric_on_the_same_draws(monkeypatch):
    from evalsuite.stats._resolve import MetricCall

    y, models = _data()
    monkeypatch.setattr(gpu, "gpu_backend", lambda: gpu._Backend("cupy", _FakeCupy, None))
    calls = [
        MetricCall(es.f1, y, models["a"], None, None, {"average": "macro"}),
        MetricCall(es.mcc, y, models["b"], None, None, {}),
    ]
    got = gpu.gpu_distributions(calls, y.size, 120, seed=11, strata=y)
    # The same draws on the CPU, each resample evaluated directly on its observations.
    draws = np.random.default_rng(11)
    groups = [np.flatnonzero(y == g) for g in np.unique(y)]
    idx = np.concatenate([g[draws.integers(0, len(g), size=(120, len(g)))] for g in groups], axis=1)
    f1 = [float(es.f1(y[i], models["a"][i], average="macro")) for i in idx]
    mcc = [float(es.mcc(y[i], models["b"][i])) for i in idx]
    assert np.allclose(got[0][0], f1, rtol=0, atol=1e-12) and np.allclose(got[1][0], mcc, rtol=0, atol=1e-12)
    assert got[0][1] == got[1][1] == 0
    plain = gpu.gpu_distributions(calls[:1], y.size, 50, seed=2, strata=None)  # unstratified
    idx = np.random.default_rng(2).integers(0, y.size, size=(50, y.size))
    assert np.allclose(plain[0][0], [float(es.f1(y[i], models["a"][i], average="macro")) for i in idx], atol=1e-12)
    res = es.compare(y, models, metrics=["accuracy", "f1"], n_resamples=200, random_state=0, resampling="gpu")
    est = {(e["model"], e["metric"]): e for e in res.estimates}
    assert est[("a", "accuracy")]["low"] < float(es.accuracy(y, models["a"])) < est[("a", "accuracy")]["high"]


def test_jax_backend_on_cpu_agrees_statistically(monkeypatch):
    pytest.importorskip("jax")
    monkeypatch.setenv("EVALSUITE_GPU_ALLOW_CPU", "1")
    y, models = _data(1, 2000)
    g = es.bootstrap_ci("f1", y, models["a"], average="macro", n_resamples=400, random_state=3, resampling="gpu")
    c = es.bootstrap_ci("f1", y, models["a"], average="macro", n_resamples=400, random_state=3)
    assert g.estimate == c.estimate
    assert abs(g.low - c.low) < 0.01 and abs(g.high - c.high) < 0.01
    again = es.bootstrap_ci(
        "f1", y, models["a"], average="macro", n_resamples=400, random_state=3, resampling="gpu"
    )
    assert repr(again) == repr(g)  # reproducible with random_state
    unstrat = es.bootstrap_ci(
        "accuracy",
        y,
        models["b"],
        n_resamples=200,
        random_state=0,
        resampling="gpu",
        stratify=False,
        method="percentile",
    )
    assert unstrat.low < unstrat.estimate < unstrat.high


def test_gpu_rejects_metrics_that_need_the_cpu_and_missing_gpus(monkeypatch):
    y, models = _data()
    monkeypatch.setattr(gpu, "gpu_backend", lambda: gpu._Backend("cupy", _FakeCupy, None))
    with pytest.raises(InputValidationError, match="confusion-matrix metrics"):
        es.bootstrap_ci("roc_auc", y % 2, y_prob=np.linspace(0, 1, y.size), resampling="gpu", n_resamples=100)
    monkeypatch.undo()
    monkeypatch.delenv("EVALSUITE_GPU_ALLOW_CPU", raising=False)
    import sys

    for mod in ("torch", "cupy", "jax"):
        monkeypatch.setitem(sys.modules, mod, None)  # not installed
    with pytest.raises(InputValidationError, match="needs a GPU"):
        gpu.gpu_backend()
    with pytest.raises(InputValidationError, match="'numpy', 'native' or 'gpu'"):
        es.bootstrap_ci("f1", y, models["a"], resampling="cuda")
