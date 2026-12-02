"""2.1.1: every formula EvalSuite used to borrow is now its own; each is checked here against the library it
replaces (SciPy, statsmodels, pandas), and the package is run with those libraries blocked."""

from __future__ import annotations

import io
import math
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

import evalsuite._spatial as spatial
from evalsuite import _models, _special, _stats, _table

sc = pytest.importorskip("scipy.special")
st = pytest.importorskip("scipy.stats")
# Wilcoxon's exact / permutation rules and ks_2samp's method names are those of SciPy >= 1.15
NEW_SCIPY = tuple(int(v) for v in __import__("scipy").__version__.split(".")[:2]) >= (1, 15)


def _close(a, b, rtol=1e-10, atol=1e-300):
    a = np.atleast_1d(np.asarray(a, dtype=float))
    b = np.atleast_1d(np.asarray(b, dtype=float))
    ok = np.isfinite(b) & (np.abs(b) > 1e-290)  # SciPy underflows to 0 where EvalSuite keeps a denormal
    np.testing.assert_allclose(a[ok], b[ok], rtol=rtol, atol=atol)


def test_normal_and_gamma():
    rng = np.random.default_rng(0)
    x = np.concatenate([np.linspace(-37, 37, 2001), rng.normal(0, 3, 500)])
    _close(_special.ndtr(x), sc.ndtr(x), 1e-12)
    p = np.concatenate(
        [10 ** -rng.uniform(0, 300, 500), rng.uniform(0, 1, 500), 1 - 10 ** -rng.uniform(1, 15, 200)]
    )
    _close(_special.ndtri(p), sc.ndtri(p), 1e-12)
    z = np.linspace(0.01, 1e4, 500)
    _close(_special.gammaln(z), sc.gammaln(z), 1e-14)
    k, xx = np.meshgrid([0.5, 1, 2, 3, 10, 40, 200, 2000], np.linspace(0.01, 400, 200))
    _close(_special.chdtrc(k, xx), sc.chdtrc(k, xx), 1e-12)
    k, pp = np.meshgrid([0.5, 1, 2, 10, 200], np.linspace(1e-6, 1 - 1e-6, 51))
    _close(_special.chi2_ppf(pp, k), st.chi2.ppf(pp, k), 1e-11)
    assert _special.ndtr(math.nan) != _special.ndtr(math.nan)
    assert _special.ndtri(0) == -math.inf and _special.ndtri(1) == math.inf and math.isnan(_special.ndtri(2))


def test_beta_t_f_binomial():
    ab = [0.1, 0.5, 1, 2.5, 10, 50, 500, 5000]
    a, b, x = (v.ravel() for v in np.meshgrid(ab, ab, np.linspace(0.001, 0.999, 41)))
    _close(_special.betainc(a, b, x), sc.betainc(a, b, x), 1e-10)
    a, b, p = (v.ravel() for v in np.meshgrid(ab, ab, np.r_[np.linspace(0.001, 0.999, 31), 1e-10, 1 - 1e-10]))
    _close(_special.betaincinv(a, b, p), sc.betaincinv(a, b, p), 1e-11)
    dfs = [0.5, 1, 2, 3, 5, 10, 29, 100, 1e3, 1e6]
    d, t = (v.ravel() for v in np.meshgrid(dfs, np.linspace(-50, 50, 201)))
    _close(_special.stdtr(d, t), sc.stdtr(d, t), 1e-10)
    d, p = (v.ravel() for v in np.meshgrid(dfs, np.linspace(1e-6, 1 - 1e-6, 151)))
    np.testing.assert_allclose(_special.stdtrit(d, p), sc.stdtrit(d, p), rtol=1e-10, atol=1e-14)
    # the Cauchy (df = 1) case has a closed form: EvalSuite is exact where SciPy loses digits near the median
    assert _special.stdtr(1, -1e-8) == pytest.approx(0.5 + math.atan(-1e-8) / math.pi, rel=1e-15)
    fd = [1, 2, 5, 30, 1e4]
    d1, d2, fx = (v.ravel() for v in np.meshgrid(fd, fd, np.r_[np.linspace(0.01, 30, 40), 200]))
    _close(_special.f_sf(fx, d1, d2), st.f.sf(fx, d1, d2), 1e-10)
    _close(_special.f_cdf(fx, d1, d2), st.f.cdf(fx, d1, d2), 1e-10)
    d1, d2, fp = (v.ravel() for v in np.meshgrid(fd, fd, np.linspace(0.001, 0.999, 21)))
    _close(_special.f_ppf(fp, d1, d2), st.f.ppf(fp, d1, d2), 1e-10)
    _close(_stats.beta.ppf(0.3, 2.5, 4), st.beta.ppf(0.3, 2.5, 4), 1e-12)
    for n in (1, 5, 20, 199, 1000):
        for pr in (0.001, 0.3, 0.5, 0.97):
            k = np.arange(-1, n + 2)
            _close(_special.bdtr(k, n, pr), st.binom.cdf(k, n, pr), 1e-10)
            _close(_special.binom_sf(k, n, pr), st.binom.sf(k, n, pr), 1e-10)
            _close(_special.binom_pmf(k, n, pr), st.binom.pmf(k, n, pr), 1e-10)


def test_frozen_distributions_and_scalars():
    assert isinstance(_stats.norm.ppf(0.975), float)
    assert _stats.norm(loc=1, scale=2).cdf(1.0) == pytest.approx(0.5)
    assert _stats.t(df=5).sf(2.0) == pytest.approx(st.t(df=5).sf(2.0), rel=1e-12)
    assert _stats.norm.isf(0.025) == pytest.approx(1.959963984540054)
    assert _stats.t.isf(0.025, 10) == pytest.approx(2.228138851986274748, rel=1e-15)  # exact (mpmath)
    assert _stats.norm.pdf(0.3, 1, 2) == pytest.approx(st.norm.pdf(0.3, 1, 2), rel=1e-14)
    assert _stats.chi2.cdf(3.0, 2) == pytest.approx(st.chi2.cdf(3.0, 2), rel=1e-13)
    assert _stats.beta.cdf(0.2, 2, 3) == pytest.approx(st.beta.cdf(0.2, 2, 3), rel=1e-13)


def test_tests_match_scipy():
    rng = np.random.default_rng(1)
    for _ in range(80):
        n, m = int(rng.integers(3, 30)), int(rng.integers(3, 30))
        x = np.round(rng.normal(size=n), int(rng.integers(0, 3)))
        y = np.round(rng.normal(size=m) + 0.3, int(rng.integers(0, 3)))
        xx = np.round(rng.normal(size=n), 1)
        for meth in ("average", "min", "max", "dense", "ordinal"):
            np.testing.assert_array_equal(_stats.rankdata(x, meth), st.rankdata(x, meth))
        if np.ptp(x) > 0 and np.ptp(xx) > 0:
            for mine, ref in ((_stats.pearsonr, st.pearsonr), (_stats.spearmanr, st.spearmanr)):
                a, b = mine(x, xx), ref(x, xx)
                assert a.statistic == pytest.approx(b.statistic, rel=1e-12, abs=1e-15)
                assert a.pvalue == pytest.approx(b.pvalue, rel=1e-10, abs=1e-15)
            a, b = _stats.linregress(x, xx), st.linregress(x, xx)
            for f in ("slope", "intercept", "rvalue", "pvalue", "stderr", "intercept_stderr"):
                assert getattr(a, f) == pytest.approx(getattr(b, f), rel=1e-10, abs=1e-15)
        for alt in ("two-sided", "less", "greater"):
            a, b = _stats.mannwhitneyu(x, y, alternative=alt), st.mannwhitneyu(x, y, alternative=alt)
            assert (a.statistic, a.pvalue) == (b.statistic, pytest.approx(b.pvalue, rel=1e-12))
            u1, u2 = np.unique(x)[:8], np.unique(y)
            a = _stats.mannwhitneyu(u1, u2, alternative=alt, method="exact")
            assert a.pvalue == pytest.approx(st.mannwhitneyu(u1, u2, alternative=alt, method="exact").pvalue)
            xp, yp = x[: min(n, m)], y[: min(n, m)]
            for zm in ("wilcox", "pratt", "zsplit") if NEW_SCIPY else ():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        b = st.wilcoxon(xp, yp, zero_method=zm, alternative=alt)
                    except ValueError:
                        continue
                a = _stats.wilcoxon(xp, yp, zero_method=zm, alternative=alt)
                assert a.statistic == b.statistic and a.pvalue == pytest.approx(b.pvalue, rel=1e-12, abs=1e-15)
            k, pr = int(rng.integers(0, n + 1)), float(rng.uniform(0.01, 0.99))
            assert _stats.binomtest(k, n, pr, alt).pvalue == pytest.approx(
                st.binomtest(k, n, pr, alternative=alt).pvalue, rel=1e-10, abs=1e-15
            )
            a, b = _stats.ks_2samp(x, y, alternative=alt), st.ks_2samp(x, y, alternative=alt)
            assert a.statistic == pytest.approx(b.statistic, rel=1e-12)
            assert a.pvalue == pytest.approx(b.pvalue, rel=1e-10, abs=1e-15)
            assert _stats.ttest_ind(x, y, alternative=alt).pvalue == pytest.approx(
                st.ttest_ind(x, y, alternative=alt).pvalue, rel=1e-10
            )
            assert _stats.ttest_ind(x, y, equal_var=False, alternative=alt).pvalue == pytest.approx(
                st.ttest_ind(x, y, equal_var=False, alternative=alt).pvalue, rel=1e-10
            )
        if np.ptp(np.r_[x, y, xx]) > 0:
            a, b = _stats.kruskal(x, y, xx), st.kruskal(x, y, xx)
            assert a.statistic == pytest.approx(b.statistic, rel=1e-12) and a.pvalue == pytest.approx(b.pvalue)
        g = [np.round(rng.normal(size=n), 1) for _ in range(int(rng.integers(3, 40)))]
        a, b = _stats.friedmanchisquare(*g), st.friedmanchisquare(*g)
        assert a.statistic == pytest.approx(b.statistic, rel=1e-12) and a.pvalue == pytest.approx(b.pvalue)
        tab = rng.integers(1, 30, size=(int(rng.integers(2, 5)), int(rng.integers(2, 5))))
        for corr in (True, False):
            a, b = _stats.chi2_contingency(tab, correction=corr), st.chi2_contingency(tab, correction=corr)
            assert (a.statistic, a.pvalue, a.dof) == (
                pytest.approx(b.statistic, rel=1e-12),
                pytest.approx(b.pvalue, rel=1e-10),
                b.dof,
            )
        assert _stats.wasserstein_distance(x, y) == pytest.approx(st.wasserstein_distance(x, y), rel=1e-12)
        pv, qv = rng.random(6), rng.random(6)
        pv[0] = 0
        from scipy.spatial.distance import jensenshannon

        assert _stats.jensenshannon(pv, qv, base=2) == pytest.approx(jensenshannon(pv, qv, base=2), rel=1e-12)


def test_large_sample_ks_and_kstwo():
    rng = np.random.default_rng(2)
    for n1, n2 in ((5, 5), (30, 30), (17, 23), (200, 301), (9000, 7000), (12000, 15000)):
        a, b = rng.normal(size=n1), rng.normal(0.05, 1, size=n2)
        for alt in ("two-sided", "less", "greater"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # SciPy warns when it falls back to the asymptotic p-value
                ref = st.ks_2samp(a, b, alternative=alt).pvalue
            assert _stats.ks_2samp(a, b, alt).pvalue == pytest.approx(ref, rel=1e-10, abs=1e-15)
    for n in (5, 50, 141, 1000, 20000, 200000):
        for d in (0.001, 0.01, 0.03, 0.1, 0.3, 0.6, 0.95):
            assert _stats.kstwo.sf(d, n) == pytest.approx(st.kstwo.sf(d, n), rel=1e-12, abs=1e-16)
            assert _stats.kstwo.cdf(d, n) == pytest.approx(st.kstwo.cdf(d, n), rel=1e-12, abs=1e-16)


def test_tukey_nct_and_optimisers():
    import scipy.optimize as so

    for k in (2, 3, 5, 10, 20):
        q = np.array([0.1, 0.5, 1, 2, 3.3, 5, 7])
        np.testing.assert_allclose(
            _stats.studentized_range.cdf(q, k, np.inf), st.studentized_range.cdf(q, k, np.inf), atol=1e-11
        )
        np.testing.assert_allclose(
            _stats.studentized_range.sf(q, k, np.inf), st.studentized_range.sf(q, k, np.inf), atol=1e-11
        )
        for p in (0.05, 0.5, 0.95, 0.99):
            assert _stats.studentized_range.ppf(p, k, np.inf) == pytest.approx(
                st.studentized_range.ppf(p, k, np.inf), rel=1e-10
            )
    with pytest.raises(NotImplementedError):
        _stats.studentized_range.cdf(1.0, 3, 10)
    for df in (1, 3, 10, 50, 300):
        for nc in (-3, 0, 0.5, 2, 5, 12):
            for x in (-5, -1, 0, 0.5, 2, 6, 20):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # older SciPy warns deep in the tail
                    ref = st.nct.cdf(x, df, nc)
                if np.isfinite(ref):  # SciPy returns NaN deep in the lower tail, where the value is ~0
                    assert _stats.nct.cdf(x, df, nc) == pytest.approx(ref, rel=1e-10, abs=1e-15)
    rng = np.random.default_rng(3)
    for _ in range(10):
        c = float(rng.normal())
        f = lambda v, c=c: (v - c) ** 3 + 0.1 * (v - c)  # noqa: E731
        assert _stats.brentq(f, -5, 5) == so.brentq(f, -5, 5)
        g = lambda v, c=c: (v - c) ** 2 + math.sin(3 * v)  # noqa: E731
        mine = _stats.minimize_scalar_bounded(g, (-5, 5), xatol=1e-10)
        ref = so.minimize_scalar(g, bounds=(-5, 5), method="bounded", options={"xatol": 1e-10})
        assert (mine.x, mine.fun, mine.nfev) == (ref.x, ref.fun, ref.nfev)
    with pytest.raises(ValueError):
        _stats.brentq(lambda v: v * v + 1, -1, 1)


@pytest.mark.parametrize("native", [True, False])
def test_nearest_pairs_and_erosion(monkeypatch, native):
    ss = pytest.importorskip("scipy.spatial")
    nd = pytest.importorskip("scipy.ndimage")
    if not native:
        monkeypatch.setattr(spatial, "core", None)
    elif spatial.core is None:
        pytest.skip("compiled core not built")
    rng = np.random.default_rng(4)
    for _ in range(20):
        d = int(rng.integers(1, 6))
        x = np.round(rng.normal(size=(int(rng.integers(1, 300)), d)), 1)
        q = np.round(rng.normal(size=(int(rng.integers(1, 200)), d)), 1)
        dist, idx = spatial.nearest(x, q)
        ref = ss.cKDTree(x).query(q, k=1)[0]
        np.testing.assert_allclose(dist, ref, rtol=1e-15, atol=0)  # cKDTree may sum in another order (1 ulp)
        np.testing.assert_allclose(np.linalg.norm(x[idx] - q, axis=1), ref, rtol=1e-15)
        r = float(rng.uniform(0, 1))
        assert spatial.pairs_within(x, r) == sorted(ss.cKDTree(x).query_pairs(r))
    for _ in range(20):
        m = rng.random(tuple(rng.integers(1, 25, size=int(rng.integers(1, 4))))) > 0.3
        it = int(rng.integers(0, 4))
        ref = (
            m
            if it == 0
            else nd.binary_erosion(
                m, structure=nd.generate_binary_structure(m.ndim, m.ndim), iterations=it, border_value=0
            )
        )
        np.testing.assert_array_equal(spatial.binary_erosion_full(m, it), ref)
    assert spatial.pairs_within(np.zeros((1, 2)), 1.0) == []
    assert spatial.nearest(np.zeros((2, 2)), np.zeros((0, 2)))[0].size == 0
    with pytest.raises(ValueError):
        spatial.nearest(np.zeros((0, 2)), np.zeros((1, 2)))


def test_native_and_python_spatial_identical(monkeypatch):
    if spatial.core is None:
        pytest.skip("compiled core not built")
    rng = np.random.default_rng(5)
    x, q = rng.normal(size=(800, 3)), rng.normal(size=(500, 3))
    a = spatial.nearest(x, q), spatial.pairs_within(x, 0.25)
    monkeypatch.setattr(spatial, "core", None)
    b = spatial.nearest(x, q), spatial.pairs_within(x, 0.25)
    np.testing.assert_array_equal(a[0][0], b[0][0])
    np.testing.assert_array_equal(a[0][1], b[0][1])
    assert a[1] == b[1]


def test_transport_matches_linear_programming():
    so = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(6)
    for _ in range(60):
        n, m = int(rng.integers(1, 10)), int(rng.integers(1, 10))
        a, b = rng.random(n), rng.random(m)
        a, b = a / a.sum(), b / b.sum()
        c = np.round(rng.random((n, m)) * 10, int(rng.integers(0, 3)))
        ae = np.zeros((n + m, n * m))
        for i in range(n):
            ae[i, i * m : (i + 1) * m] = 1
        for j in range(m):
            ae[n + j, j::m] = 1
        ref = so.linprog(c.ravel(), A_eq=ae[:-1], b_eq=np.r_[a, b][:-1], bounds=(0, None), method="highs").fun
        assert spatial.transport_cost(a, b, c) == pytest.approx(ref, rel=1e-12, abs=1e-14)


def test_models_match_statsmodels():
    pd = pytest.importorskip("pandas")
    sm = pytest.importorskip("statsmodels.api")
    smf = pytest.importorskip("statsmodels.formula.api")
    rng = np.random.default_rng(7)
    for trial in range(10):
        groups = int(rng.integers(4, 20))
        g = np.repeat(np.arange(groups), rng.integers(1, 7, size=groups))
        u = rng.normal(0, 0.7, groups)[g]
        binary = trial % 2 == 0
        frames = []
        for k in range(3):
            v = (rng.random(g.size) < 1 / (1 + np.exp(-(0.3 * k + u)))) if binary else rng.normal(0.2 * k + u, 1)
            frames.append(pd.DataFrame({"value": np.asarray(v, float), "model": f"m{k}", "cluster": g}))
        df = pd.concat(frames, ignore_index=True)
        df["model"] = pd.Categorical(df["model"], categories=["m0", "m1", "m2"])
        x = np.column_stack([np.ones(len(df))] + [(df["model"] == f"m{k}").to_numpy(float) for k in (1, 2)])
        fam = sm.families.Binomial() if binary else sm.families.Gaussian()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = smf.gee(
                "value ~ C(model)", "cluster", df, family=fam, cov_struct=sm.cov_struct.Exchangeable()
            ).fit()
        mine = _models.gee_exchangeable(df["value"].to_numpy(float), x, df["cluster"].to_numpy(), binomial=binary)
        np.testing.assert_allclose(mine.params, ref.params.to_numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(mine.bse, ref.bse.to_numpy(), rtol=1e-6)
        np.testing.assert_allclose(mine.pvalues, ref.pvalues.to_numpy(), rtol=1e-5, atol=1e-9)


def test_mixed_model_reml():
    # balanced one-way random-intercept design: the REML variance ratio has a closed form (ANOVA estimator)
    rng = np.random.default_rng(8)
    groups, per = 30, 4
    g = np.repeat(np.arange(groups), per)
    y = rng.normal(0, 1, groups)[g] + rng.normal(0, 1, g.size)
    fit = _models.lmm_random_intercept(y, np.ones((g.size, 1)), g)
    means = y.reshape(groups, per).mean(axis=1)
    msb = per * np.sum((means - y.mean()) ** 2) / (groups - 1)
    msw = np.sum((y.reshape(groups, per) - means[:, None]) ** 2) / (groups * (per - 1))
    assert msb > msw  # a positive variance estimate, so REML equals ANOVA here
    assert fit.params[0] == pytest.approx(y.mean(), rel=1e-12)
    assert fit.bse[0] == pytest.approx(math.sqrt(msb / (groups * per)), rel=1e-6)
    assert not fit.boundary
    # no cluster effect at all: the variance sits on the boundary and the fit is least squares
    y0 = np.tile(np.arange(per, dtype=float), groups)
    fit0 = _models.lmm_random_intercept(y0, np.ones((g.size, 1)), g)
    assert fit0.boundary and fit0.params[0] == pytest.approx(y0.mean())


def test_table_reader_matches_pandas():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(9)
    for _ in range(60):
        n = int(rng.integers(1, 25))
        cols = {
            "i": [str(v) for v in rng.integers(-5, 5, n)],
            "f": [f"{v:.3f}" for v in rng.normal(size=n)],
            "s": [str(rng.choice(["a", "b", "yes"])) for _ in range(n)],
            "b": [str(rng.choice(["True", "False", "true"])) for _ in range(n)],
        }
        for c in cols:
            for k in range(n):
                if rng.random() < 0.1:
                    cols[c][k] = str(rng.choice(["", "NA", "nan", "null"]))
        text = ",".join(cols) + "\n" + "\n".join(",".join(cols[c][k] for c in cols) for k in range(n)) + "\n"
        ref, mine = pd.read_csv(io.StringIO(text)), _table.read_table(io.StringIO(text))
        assert mine.columns == list(ref.columns) and len(mine) == len(ref)
        for c in cols:
            a, b = ref[c].to_numpy(), mine[c].to_numpy()
            assert a.dtype.kind == b.dtype.kind
            assert all(u == v or (u != u and v != v) for u, v in zip(a.tolist(), b.tolist()))
            np.testing.assert_array_equal(mine[c].isna().to_numpy(), ref[c].isna().to_numpy())
    t = _table.read_table(io.StringIO('[{"a": 1, "b": "x"}, {"a": 2, "b": null}]'), kind="json")
    assert t["a"].to_numpy().dtype.kind == "i" and t[["a", "b"]].isna().any(axis=1).to_numpy().tolist() == [
        False,
        True,
    ]
    t = _table.read_table(io.StringIO('{"a": 1.5, "c": true}\n{"a": 2, "c": false}\n'), kind="jsonl")
    assert t["a"].to_numpy().tolist() == [1.5, 2.0] and t["c"].dtype == bool
    t = _table.read_table(io.StringIO('{"a": [1, 2], "b": {"0": "x", "1": "y"}}'), kind="json")
    assert t.loc[np.array([False, True])]["b"].astype(str).to_numpy().tolist() == ["y"]
    assert t.reset_index(drop=True) is t and t.to_numpy().shape == (2, 2)
    with pytest.raises(ValueError):
        _table.read_table(io.StringIO(""))
    with pytest.raises(ValueError):
        _table.Table({"a": [1], "b": [1, 2]})


def test_package_runs_without_scipy_pandas_statsmodels(tmp_path):
    """Block SciPy, pandas, statsmodels and scikit-learn and run representative functions in a fresh process."""
    src = Path(__file__).resolve().parents[1] / "src"
    csv = tmp_path / "pred.csv"
    rng = np.random.default_rng(10)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.4 + rng.random(200) * 0.55, 0.02, 0.98)
    csv.write_text("target,prob\n" + "\n".join(f"{a},{b:.4f}" for a, b in zip(y, p)))
    code = textwrap.dedent(
        f"""
        import sys, importlib.abc
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name.split(".")[0] in ("scipy", "pandas", "statsmodels", "sklearn"):
                    raise ImportError(name)
        sys.meta_path.insert(0, Block())
        sys.path.insert(0, {str(src)!r})
        import numpy as np, evalsuite as es
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 300); p = np.clip(y * 0.4 + rng.random(300) * 0.55, 0.02, 0.98); yh = (p > 0.5) * 1
        es.compare(y, {{"a": yh, "b": 1 - yh}}, random_state=0, n_resamples=200)
        es.mann_whitney_test(rng.normal(size=6), rng.normal(size=7))
        es.wilcoxon_test(np.round(rng.normal(size=10), 1), np.round(rng.normal(size=10), 1))
        es.shapiro_wilk_test(rng.normal(size=30))
        es.friedman_test(*[rng.normal(size=8) for _ in range(40)])
        es.decision_curve(y, p, n_resamples=100, random_state=0)
        es.clustered_comparison(y, {{"a": yh, "b": 1 - yh}}, np.repeat(np.arange(50), 6))
        es.clustered_comparison(p, {{"a": p + rng.normal(0, .1, 300), "b": p + rng.normal(0, .2, 300)}},
                                np.repeat(np.arange(50), 6), outcome="error", method="mixed")
        es.find_failing_slices(y, yh, features={{"a": rng.integers(0, 3, 300)}}, min_size=20)
        es.data_issues({{"x": rng.normal(size=100), "z": np.round(rng.normal(size=100), 1)}})
        m = np.zeros((40, 40), bool); m[5:30, 8:33] = True
        es.boundary_iou(m[None], np.roll(m, 2, axis=0)[None])
        es.auto_report({str(csv)!r})
        assert not any(k.split(".")[0] in ("scipy", "pandas", "statsmodels") for k in sys.modules)
        print("ok")
        """
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)  # noqa: S603
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip().endswith("ok")


def test_special_function_edges():
    nan, inf = math.nan, math.inf
    s = _special
    for fn, args in [
        (s.ndtr, [(nan,)]),
        (s.norm_sf, [(nan,)]),
        (s.ndtri, [(nan,), (-0.1,), (0.0,), (1.0,)]),
        (s.gammaln, [(0.0,), (-2.0,), (-1.5,)]),
        (s.gammainc, [(nan, 1), (0, 1), (1, -1), (1, 0), (1, inf)]),
        (s.gammaincc, [(nan, 1), (0, 1), (1, -1), (1, 0), (1, inf)]),
        (s.chi2_cdf, [(-1, 2), (0, 2)]),
        (s.chi2_ppf, [(nan, 2), (-1, 2), (0, 2), (1, 2), (0.5, -1)]),
        (s.betainc, [(nan, 1, 0.5), (1, 1, 0), (1, 1, 1), (1, 1, 2)]),
        (s.betaincinv, [(nan, 1, 0.5), (1, 1, 0), (1, 1, 1)]),
        (s.t_sf, [(nan, 3), (1, -1), (1, inf), (inf, 3), (-inf, 3)]),
        (s.t_cdf, [(nan, 3), (1, -1)]),
        (s.t_ppf, [(nan, 3), (-1, 3), (0, 3), (1, 3), (0.5, 3), (0.3, inf), (0.3, -1)]),
        (s.f_sf, [(nan, 1, 1), (-1, 2, 3), (inf, 2, 3), (1, -1, 3)]),
        (s.f_cdf, [(nan, 1, 1), (-1, 2, 3), (inf, 2, 3), (1, -1, 3)]),
        (s.f_ppf, [(nan, 1, 1), (0, 2, 3), (1, 2, 3), (-1, 2, 3)]),
        (s.bdtr, [(nan, 3, 0.5), (-1, 3, 0.5), (5, 3, 0.5), (1, 3, 0), (1, 3, 1), (1, 3, 2)]),
        (s.binom_sf, [(nan, 3, 0.5), (-1, 3, 0.5), (5, 3, 0.5), (1, 3, 0), (1, 3, 1), (1, 3, 2)]),
        (s.binom_pmf, [(-1, 3, 0.5), (1.5, 3, 0.5), (0, 3, 0), (1, 3, 0), (3, 3, 1), (1, 3, 1)]),
    ]:
        for a in args:
            st_ref = {
                "ndtr": sc.ndtr,
                "norm_sf": lambda x: st.norm.sf(x),
                "ndtri": sc.ndtri,
                "gammaln": sc.gammaln,
                "gammainc": sc.gammainc,
                "gammaincc": sc.gammaincc,
                "chdtrc": sc.chdtrc,
                "chi2_cdf": st.chi2.cdf,
                "chi2_ppf": st.chi2.ppf,
                "betainc": sc.betainc,
                "betaincinv": sc.betaincinv,
                "t_sf": st.t.sf,
                "t_cdf": st.t.cdf,
                "t_ppf": st.t.ppf,
                "f_sf": st.f.sf,
                "f_cdf": st.f.cdf,
                "f_ppf": st.f.ppf,
                "bdtr": st.binom.cdf,
                "binom_sf": st.binom.sf,
                "binom_pmf": st.binom.pmf,
                "betainc_public": sc.betainc,
            }[fn.__name__]
            got, ref = fn(*a), float(st_ref(*a))
            assert (math.isnan(got) and math.isnan(ref)) or got == pytest.approx(ref), (fn.__name__, a, got, ref)


def test_stats_edges():
    rng = np.random.default_rng(11)
    assert (
        math.isnan(_special.chdtrc(2, -1)) and _special.chi2_sf(-1, 2) == 1.0
    )  # SciPy's answer varies by version
    assert _stats.rankdata([]).size == 0
    with pytest.raises(ValueError):
        _stats.rankdata([1, 2], "bogus")
    assert math.isnan(_stats.pearsonr([1, 1, 1], [1, 2, 3]).statistic)
    with pytest.raises(ValueError):
        _stats.pearsonr([1], [1])
    assert _stats.pearsonr([1, 2], [2, 1]).pvalue == 1.0
    assert math.isnan(_stats.spearmanr([1, 1, 1], [1, 2, 3]).statistic)
    sr = _stats.spearmanr([1, 2, 3, 4], [2, 4, 6, 8])
    assert sr.statistic == 1.0 and list(sr) == [sr[0], sr[1]]
    lr = _stats.linregress([1, 2], [3, 5])
    assert (lr.slope, lr.pvalue) == (2.0, 0.0) and len(list(lr)) == 5
    assert _stats.linregress([1, 2], [3, 3]).pvalue == 1.0
    with pytest.raises(ValueError):
        _stats.linregress([1, 1], [1, 2])
    with pytest.raises(ValueError):
        _stats.binomtest(5, 3)
    with pytest.raises(ValueError):
        _stats.binomtest(1, 3, alternative="bogus")
    assert _stats.binomtest(3, 6, 0.5).pvalue == pytest.approx(st.binomtest(3, 6, 0.5).pvalue)
    with pytest.raises(ValueError):
        _stats.wilcoxon([1, 2], [1, 3], zero_method="bogus")
    assert math.isnan(_stats.wilcoxon([], []).pvalue)
    d = np.round(rng.normal(size=60), 1)
    for corr in (True, False) if NEW_SCIPY else ():
        for alt in ("two-sided", "less", "greater"):
            ref = st.wilcoxon(d, correction=corr, alternative=alt, method="asymptotic")
            got = _stats.wilcoxon(d, correction=corr, alternative=alt, method="asymptotic")
            assert got.pvalue == pytest.approx(ref.pvalue, rel=1e-12)
    a, b = rng.normal(size=20), rng.normal(size=25)
    for alt in ("two-sided", "less", "greater"):
        ref = st.mannwhitneyu(a, b, use_continuity=False, alternative=alt, method="asymptotic")
        got = _stats.mannwhitneyu(a, b, use_continuity=False, alternative=alt, method="asymptotic")
        assert got.pvalue == pytest.approx(ref.pvalue, rel=1e-12)
    assert _stats.mannwhitneyu([1, 2, 3], [4, 5, 6, 7], method="exact").pvalue == pytest.approx(
        st.mannwhitneyu([1, 2, 3], [4, 5, 6, 7], method="exact").pvalue
    )
    with pytest.raises(ValueError):
        _stats.kruskal([1, 1], [1, 1])
    with pytest.raises(ValueError):
        _stats.friedmanchisquare([1, 2], [2, 3])
    with pytest.raises(ValueError):
        _stats.chi2_contingency([[-1, 2], [3, 4]])
    with pytest.raises(ValueError):
        _stats.chi2_contingency([[0, 0], [3, 4]])
    r = _stats.chi2_contingency([[5, 5]])
    assert (r.statistic, r.pvalue, r.dof) == (0.0, 1.0, 0) and len(list(r)) == 4
    with pytest.raises(ValueError):
        _stats.ks_2samp([], [1])
    for n1, n2 in ((3, 5), (40, 40), (25, 60)) if NEW_SCIPY else ():
        x, y = rng.normal(size=n1), rng.normal(0.4, 1, size=n2)
        for m in ("exact", "asymp"):
            for alt in ("two-sided", "less", "greater"):
                ref = st.ks_2samp(x, y, alternative=alt, method=m).pvalue
                assert _stats.ks_2samp(x, y, alternative=alt, method=m).pvalue == pytest.approx(ref, rel=1e-10)
    for n in (5, 20, 60, 140, 141, 500, 50000):
        for x in (0.0, 1e-4, 0.5 / n, 0.8 / n, 1.0 / n + 1e-6, 0.03, 0.08, 0.12, 0.2, 0.35, 0.55, 0.99, 1.0):
            for f in ("cdf", "sf"):
                assert getattr(_stats.kstwo, f)(x, n) == pytest.approx(
                    getattr(st.kstwo, f)(x, n), rel=1e-9, abs=1e-15
                )
    assert _stats._smirnov(5, 0) == 1.0 and _stats._smirnov(5, 1) == 0.0
    assert _stats._kolmogn_dmtw(5, 1.0) == 1.0 and _stats._kolmogn_dmtw(5, 0.05) == 0.0
    assert _stats._kolmogn_pelzgood(5, 0.0) == 0.0 and _stats._kolmogn_pelzgood(5, 1.0) == 1.0
    assert _stats._kolmogn_pelzgood(50000, 1e-4) == 0.0
    assert _stats.studentized_range.cdf(0.0, 3, np.inf) == 0.0
    assert _stats.studentized_range.cdf(np.inf, 3, np.inf) == 1.0
    assert _stats.studentized_range.ppf([0.0, 1.0], 3, np.inf).tolist() == [0.0, math.inf]
    assert math.isnan(_stats.nct.cdf(1.0, -1, 1))
    assert _stats.nct.cdf(np.inf, 5, 1) == 1.0 and _stats.nct.cdf(0.0, 5, 1.5) == pytest.approx(
        st.nct.cdf(0, 5, 1.5)
    )
    assert _stats.nct.sf(1.0, 5, 0.5) == pytest.approx(st.nct.sf(1.0, 5, 0.5), rel=1e-10)
    assert _stats.nct.cdf(1.0, 5, 0.0) == pytest.approx(st.t.cdf(1.0, 5), rel=1e-12)
    assert _stats.brentq(lambda v: v, 0.0, 1.0) == 0.0 and _stats.brentq(lambda v: v - 1, 0.0, 1.0) == 1.0
    assert _stats.brentq(lambda v, c: v - c, -1, 3, args=(0.5,)) == pytest.approx(0.5)
    with pytest.raises(RuntimeError):
        _stats.brentq(lambda v: math.copysign(1, v - 0.3), 0.0, 1.0, maxiter=3)
    assert not _stats.minimize_scalar_bounded(lambda v: (v - 0.3) ** 2, (0, 1), maxiter=3).success
    assert _stats.jensenshannon([1, 0], [1, 0]) == 0.0 and _stats.jensenshannon([1, 1], [1, 0], base=None) > 0


def test_table_and_models_edges(tmp_path):
    t = _table.Table({})
    assert len(t) == 0 and t.to_numpy().shape == (0, 0)
    t = _table.read_table(io.StringIO("a,b\n1\n\n,\n"))
    assert len(t) == 2 and np.isnan(t["b"].to_numpy()).all()
    f = tmp_path / "x.tsv"
    f.write_text("a\tb\n1\tx\n")
    assert _table.read_table(str(f), sep="\t")["b"].to_numpy().tolist() == ["x"]
    assert (
        len(_table.Column(np.array([1, 2]))) == 2 and _table.Column(np.array([1.5])).astype(int).to_numpy()[0] == 1
    )
    fit = _models.gee_exchangeable(
        np.array([0.0, 1, 1, 0, 1, 1]), np.ones((6, 1)), np.array([0, 0, 1, 1, 2, 2]), binomial=True
    )
    assert fit.converged and np.isfinite(fit.bse[0])
