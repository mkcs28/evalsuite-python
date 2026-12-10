"""Thread-parallel resampling (free-threaded Python) and the compiled regression bootstrap give the same values
as the single-threaded and NumPy paths."""

import sys

import numpy as np
import pytest

import evalsuite as es
from evalsuite import _native
from evalsuite.core.exceptions import InputValidationError
from evalsuite.stats import _resolve, intervals


def _ci(*args, **kw):
    return repr(es.bootstrap_ci(*args, n_resamples=300, random_state=1, **kw))


def test_python_threads_respects_gil_and_cap(monkeypatch):
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: True, raising=False)
    assert _native.python_threads() == 1
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: False, raising=False)
    monkeypatch.setattr(_native, "_usable_cpus", lambda: 8)
    monkeypatch.setenv("EVALSUITE_NUM_THREADS", "3")
    assert _native.python_threads() == 3
    monkeypatch.setenv("EVALSUITE_NUM_THREADS", "junk")
    assert _native.python_threads() == 8
    monkeypatch.delattr(sys, "_is_gil_enabled", raising=False)
    assert _native.python_threads() == 1


def median_abs_error(y_true, y_pred):
    return float(np.median(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


@pytest.mark.parametrize("metric", [median_abs_error, "f1"])
def test_threaded_resamples_identical(monkeypatch, metric):
    rng = np.random.default_rng(0)
    if metric == "f1":
        a, b = rng.integers(0, 2, 300), rng.integers(0, 2, 300)
        monkeypatch.setattr(intervals, "core", None)
        monkeypatch.setattr(_resolve, "core", None)
    else:
        a = rng.normal(size=300)
        b = a + rng.normal(size=300)
    single = _ci(metric, a, b)
    monkeypatch.setattr(intervals, "python_threads", lambda: 4)
    assert _ci(metric, a, b) == single


def test_threaded_resamples_count_failures(monkeypatch):
    # A metric that is undefined on some resamples: failures are counted across threads as without threads.
    y = np.array([0] * 3 + [1] * 297)
    p = y.copy()
    single = es.bootstrap_ci("mcc", y, p, n_resamples=400, random_state=2, method="percentile", stratify=False)
    monkeypatch.setattr(intervals, "python_threads", lambda: 3)
    threaded = es.bootstrap_ci("mcc", y, p, n_resamples=400, random_state=2, method="percentile", stratify=False)
    assert repr(threaded) == repr(single)


@pytest.mark.parametrize("metric", ["mae", "mean_bias_error", "max_error", "mse", "rmse", "r2"])
def test_regression_bootstrap_core_matches_numpy(monkeypatch, metric):
    rng = np.random.default_rng(3)
    yt = rng.normal(size=400) * 100
    yp = yt + rng.normal(size=400)
    fast = _ci(metric, yt, yp)
    monkeypatch.setattr(_resolve, "core", None)
    assert _ci(metric, yt, yp) == fast


def test_regression_bootstrap_constant_target():
    yt = np.ones(50)
    with pytest.warns(Warning):
        ci = es.bootstrap_ci("r2", yt, yt + 0.0, n_resamples=200, random_state=0, method="percentile")
    assert ci.estimate == 1.0


def test_adjust_pvalues_negative_zero():
    p = np.array([-0.0, 0.01, 0.5, 0.0])
    for method in ("holm", "hochberg", "bh", "by", "bonferroni"):
        assert not np.signbit(es.adjust_pvalues(p, method=method)).any()


def test_gammaln_table_grows_safely_across_threads():
    # Threads growing the shared lgamma table at once must never index a shorter table.
    from concurrent.futures import ThreadPoolExecutor

    from evalsuite import _special

    _special._LGAMMA_TABLE = _special._LGAMMA_TABLE[:2].copy()
    tops = [50, 5000, 300, 40000, 1200, 9000] * 20

    def run(top):
        k = np.arange(1, top + 1, dtype=float)
        return float(_special.gammaln(k)[-1])

    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(run, tops))
    import math

    assert got == [math.lgamma(t) for t in tops]


def test_set_num_threads_and_cpu_info():
    info = es.cpu_info()
    assert info["usable_cpus"] >= 1 and info["threads"] >= 1
    try:
        assert es.set_num_threads(1) == 1 == es.get_num_threads()
        if _native.core is not None:
            assert es.cpu_info()["core_threads"] == 1
        assert es.set_num_threads(3) == 3
    finally:
        es.set_num_threads(None)
    assert es.get_num_threads() == (_native._env_threads() or _native._usable_cpus())
    for bad in (-1, 1.5, True, "2", 10**30):
        with pytest.raises(InputValidationError):
            es.set_num_threads(bad)


def test_cgroup_quota_and_topology(monkeypatch, tmp_path):
    import builtins

    real_open = builtins.open
    files = {"/sys/fs/cgroup/cpu.max": "150000 100000\n"}

    def fake_open(path, *a, **k):
        if path in files:
            f = tmp_path / "f"
            f.write_text(files[path])
            return real_open(f, *a, **k)
        if str(path).startswith("/sys/fs/cgroup"):
            raise OSError
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(_native.os, "process_cpu_count", lambda: 16, raising=False)
    assert _native._cgroup_cpus() == 1.5
    assert _native._usable_cpus() == 2
    files["/sys/fs/cgroup/cpu.max"] = "max 100000\n"
    assert _native._cgroup_cpus() is None
    del files["/sys/fs/cgroup/cpu.max"]
    files["/sys/fs/cgroup/cpu/cpu.cfs_quota_us"] = "400000"
    files["/sys/fs/cgroup/cpu/cpu.cfs_period_us"] = "100000"
    assert _native._cgroup_cpus() == 4.0
    assert _native._physical_cores() is None or _native._physical_cores() >= 1


def test_parallel_compare_identical(monkeypatch):
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 3000)
    models = {f"m{i}": np.where(rng.random(3000) < 0.7 + 0.05 * i, y, 1 - y) for i in range(3)}
    probs = {f"m{i}": np.clip(y * 0.2 * i + rng.random(3000) * 0.8, 0, 1) for i in range(3)}

    def run():
        return repr(
            es.compare(
                y,
                models,
                probabilities=probs,
                metrics=["accuracy", "mcc", "roc_auc"],
                n_resamples=300,
                random_state=1,
            ).to_dict()
        )

    monkeypatch.setattr(intervals, "get_num_threads", lambda: 1)
    serial = run()
    monkeypatch.setattr(intervals, "get_num_threads", lambda: 4)
    monkeypatch.setattr(intervals, "_PARALLEL_MIN_ELEMENTS", 1)
    monkeypatch.setattr(intervals, "_CHUNK_ELEMENTS", 3000 * 64)  # several chunks: the draw-ahead path
    assert run() == serial
    strata = repr(
        es.compare(y, models, metrics=["accuracy"], n_resamples=200, random_state=2, stratify=True).to_dict()
    )
    monkeypatch.setattr(intervals, "get_num_threads", lambda: 1)
    assert (
        repr(es.compare(y, models, metrics=["accuracy"], n_resamples=200, random_state=2, stratify=True).to_dict())
        == strata
    )


def test_data_columns_pandas_polars_and_mapping():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    df = pd.DataFrame({"label": y, "pred": np.where(rng.random(200) < 0.8, y, 1 - y), "prob": rng.random(200)})
    df["w"] = 1.0
    ref = repr(es.evaluate(df.label.to_numpy(), df.pred.to_numpy(), y_prob=df.prob.to_numpy()).to_dict())
    assert repr(es.evaluate("label", "pred", y_prob="prob", data=df).to_dict()) == ref
    as_dict = {k: df[k].to_numpy() for k in df.columns}
    assert repr(es.evaluate("label", "pred", y_prob="prob", data=as_dict).to_dict()) == ref
    pl = pytest.importorskip("polars")
    assert repr(es.evaluate("label", "pred", y_prob="prob", data=pl.from_pandas(df)).to_dict()) == ref
    c1 = es.compare(
        "label",
        {"a": "pred"},
        probabilities={"a": "prob"},
        data=df,
        random_state=0,
        n_resamples=100,
        sample_weight="w",
        _allow_single=True,
    )
    c2 = es.compare(
        df.label.to_numpy(),
        {"a": df.pred.to_numpy()},
        probabilities={"a": df.prob.to_numpy()},
        random_state=0,
        n_resamples=100,
        sample_weight=df.w.to_numpy(),
        _allow_single=True,
    )
    assert repr(c1.to_dict()) == repr(c2.to_dict())
    b1 = es.bootstrap_ci("f1", "label", "pred", data=df, random_state=0, n_resamples=100)
    assert repr(b1) == repr(es.bootstrap_ci("f1", y, df.pred.to_numpy(), random_state=0, n_resamples=100))
    for data in (df, as_dict, [1, 2]):
        with pytest.raises(InputValidationError, match="no column"):
            es.evaluate("missing", "pred", data=data)


def test_progress_bar_does_not_change_results(monkeypatch, capsys):
    import builtins

    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    models = {"a": np.where(rng.random(400) < 0.8, y, 1 - y), "b": np.where(rng.random(400) < 0.7, y, 1 - y)}
    plain = repr(es.compare(y, models, metrics=["accuracy", "f1"], n_resamples=200, random_state=0).to_dict())
    real_import = builtins.__import__

    def no_tqdm(name, *a, **k):  # the plain stderr line
        if name.startswith("tqdm"):
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_tqdm)
    shown = es.compare(y, models, metrics=["accuracy", "f1"], n_resamples=200, random_state=0, progress=True)
    assert repr(shown.to_dict()) == plain
    assert "EvalSuite compare" in capsys.readouterr().err
    r = es.evaluate(y, models["a"], ci="bootstrap", n_resamples=100, random_state=0, progress=True)
    assert "ci_low" in r["accuracy"].params and "EvalSuite evaluate" in capsys.readouterr().err
    monkeypatch.setattr(intervals, "_CHUNK_ELEMENTS", 400 * 50)
    es.compare(y, models, metrics=["accuracy"], n_resamples=200, random_state=0, stratify=False, progress=True)
    assert "100.0%" in capsys.readouterr().err


def test_progress_bar_with_tqdm():
    pytest.importorskip("tqdm")
    from evalsuite.core.progress import Progress, progress_scope

    with progress_scope(True, "x") as bar:
        assert isinstance(bar, Progress)
        bar.add_total(2)
        bar.step()
        bar.step()
        with progress_scope(True, "inner") as inner:
            assert inner is bar  # nested calls share the outer display
    with progress_scope(False, "off") as none:
        assert none is None


def test_shared_code_counts_per_model_and_batch():
    # Several confusion-matrix metrics of one model share counts; different models never do.
    rng = np.random.default_rng(4)
    y = rng.integers(0, 3, 500)
    models = {"a": np.where(rng.random(500) < 0.8, y, (y + 1) % 3), "b": np.where(rng.random(500) < 0.6, y, 0)}
    metrics = ["accuracy", "f1", "mcc", "balanced_accuracy"]
    together = es.compare(y, models, metrics=metrics, n_resamples=150, random_state=7)
    for m in metrics:
        alone = es.compare(y, models, metrics=[m], n_resamples=150, random_state=7)
        assert repr([e for e in together.estimates if e["metric"] == m]) == repr(list(alone.estimates))
