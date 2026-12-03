"""2.1.2: bug fixes found by fuzzing the public API, and the speed work (each checked to give the same results)."""

from __future__ import annotations

import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import evalsuite as es
import evalsuite._spatial as spatial
from evalsuite import _special, _stats
from evalsuite.core.exceptions import InputValidationError


def test_nan_score_is_rejected_not_hung():
    """A NaN probability used to send the compiled DeLong ranking into an endless loop (report_card hung)."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 40).astype(float)
    p = rng.random(40)
    p[-1] = np.nan
    for fn in (es.report_card, es.roc_auc_ci):
        with pytest.raises(InputValidationError, match="NaN"):
            fn(y, p)
    with pytest.raises(InputValidationError, match="numbers"):
        es.report_card(np.array(["a", "b"] * 20), np.array(["b", "a"] * 20))


def test_compiled_ranks_terminate_on_nan():
    """Run in a child process with a timeout, so a regression shows as a failure rather than a hung suite."""
    src = Path(__file__).resolve().parents[1] / "src"
    code = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(src)!r})
        import numpy as np
        from evalsuite._native import core, array_view
        if core is None:
            print("skip"); raise SystemExit
        keep = np.array([True, False, True])
        col = np.array([0.2, np.nan, 0.7])
        out = core.delong_ranks(array_view(keep, np.bool_)[1], [array_view(col, np.float64)[1]])
        print("ok", len(out))
        """
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)  # noqa: S603
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.split()[0] in ("ok", "skip")


def test_array_paths_are_bit_identical_to_scalars():
    x = np.r_[np.linspace(-40, 40, 2001), np.nan, np.inf, -np.inf]
    np.testing.assert_array_equal(_special.ndtr(x), [_special._ndtr(v) for v in x])
    np.testing.assert_array_equal(_special.norm_sf(x), [_special._norm_sf(v) for v in x])
    np.testing.assert_allclose(_special.norm_pdf(x[:-3]), [_special._norm_pdf(v) for v in x[:-3]], rtol=1e-15)
    k = np.arange(1.0, 3000.0)
    np.testing.assert_array_equal(_special.gammaln(k), [math.lgamma(v) for v in k])
    mixed = np.array([0.5, 2.5, 7.0, -1.5])
    np.testing.assert_array_equal(_special.gammaln(mixed), [math.lgamma(v) for v in mixed])
    assert _special.gammaln(np.array([0.0, 2.0]))[0] == math.inf
    big = np.array([2_000_000.0])  # beyond the table: computed directly
    assert _special.gammaln(big)[0] == math.lgamma(2_000_000.0)
    assert isinstance(_special.ndtr(np.float64(0.3)), float) and isinstance(_special.norm_pdf(1), float)


def test_tukey_batch_matches_single_and_scipy():
    st = pytest.importorskip("scipy.stats")
    for k in (2, 3, 10, 50):
        q = np.r_[np.linspace(0.05, 12, 60), 0.0, -1.0, np.inf, np.nan]
        batch = _stats.studentized_range.cdf(q, k, np.inf)
        single = [_stats._ptukey_inf(v, k) if not np.isnan(v) else math.nan for v in q]
        np.testing.assert_array_equal(batch, single)
        ok = np.isfinite(q)
        np.testing.assert_allclose(batch[ok], st.studentized_range.cdf(q[ok], k, np.inf), atol=1e-13)


def test_transport_compiled_equals_python(monkeypatch):
    if spatial.core is None:
        pytest.skip("compiled core not built")
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, m = int(rng.integers(1, 30)), int(rng.integers(1, 30))
        a, b = rng.random(n), rng.random(m)
        a, b = a / a.sum(), b / b.sum()
        c = np.round(rng.random((n, m)) * 10, int(rng.integers(0, 4)))
        native = spatial.transport_cost(a, b, c)
        monkeypatch.setattr(spatial, "core", None)
        assert spatial.transport_cost(a, b, c) == native  # bit-identical
        monkeypatch.undo()


def test_erosion_small_and_degenerate():
    nd = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(2)
    for _ in range(200):
        m = rng.random(tuple(rng.integers(1, 20, size=int(rng.integers(1, 4))))) > rng.uniform(0.05, 0.6)
        it = int(rng.integers(1, 6))
        ref = nd.binary_erosion(m, structure=nd.generate_binary_structure(m.ndim, m.ndim), iterations=it)
        np.testing.assert_array_equal(spatial.binary_erosion_full(m, it), ref)


def test_isotonic_same_result_one_sort():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 5000)
    p = np.round(np.clip(y * 0.3 + rng.random(5000) * 0.7, 0, 1), 3)  # many ties
    from sklearn.isotonic import IsotonicRegression

    cal = es.recalibrate(y, p, method="isotonic")
    ref = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
    np.testing.assert_allclose(cal.transform(p), ref.predict(p), atol=1e-12)


def test_benchmarks_run_without_scipy(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    code = textwrap.dedent(
        f"""
        import sys, importlib.abc, warnings
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name.split(".")[0] in ("scipy", "sklearn", "statsmodels", "pycocotools"):
                    raise ImportError(name)
        sys.meta_path.insert(0, Block())
        sys.path.insert(0, {str(src)!r})
        warnings.simplefilter("ignore")
        from evalsuite.benchmarks import run_benchmarks
        for suite in ("clinical", "vision"):
            r = run_benchmarks(sizes=(500,), suite=suite, repeat=1)
            assert r.rows
        print("ok")
        """
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)  # noqa: S603
    assert res.returncode == 0, res.stderr[-3000:]


def test_wrong_input_types_give_clear_errors():
    """Found by fuzzing: these raised raw AttributeError / IndexError / TypeError from inside the code."""
    arr = np.array([0.1, 0.2])
    with pytest.raises(InputValidationError, match="runs must map"):
        es.cost_quality_report(arr)
    with pytest.raises(InputValidationError, match="history entry"):
        es.history_diff(arr, arr)
    with pytest.raises(InputValidationError, match="history entries"):
        es.history_html([1.0, 2.0])
    with pytest.raises(InputValidationError, match="history entries"):
        es.history_html("not a list")
    with pytest.raises(InputValidationError, match="Benchmark name"):
        es.load_benchmark(None)
    with pytest.raises(InputValidationError, match="HTML string"):
        es.make_interactive(None)
    with pytest.raises(KeyError, match="metric id string"):
        es.metric_info(None)
    with pytest.raises(InputValidationError, match="pattern"):
        es.format_compliance(["a", "b"], np.array(["a"]))


def test_bland_altman_huge_values_do_not_overflow():
    rng = np.random.default_rng(4)
    a = rng.normal(size=40) * 1e300
    b = a + rng.normal(size=40) * 1e299
    r = es.bland_altman(a, b)  # used to raise OverflowError from float ** 2
    assert r is not None
    lr = _stats.linregress(a, b)
    assert not math.isnan(lr.slope)


@pytest.mark.parametrize("df", [1e4, 1e6, 1e8, 1e12, 1e16])
def test_t_tail_exact_at_huge_degrees_of_freedom(df):
    """2.1.1's continued fraction lost about log10(df) digits here (0.12 relative error at df = 1e16); the
    DiDonato–Morris asymptotic expansion keeps it at rounding."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 40
    for t in (0.3, 1.0, 2.0346, 5.0, 15.0):
        x = mp.mpf(df) / (df + mp.mpf(t) ** 2)
        exact = mp.betainc(mp.mpf(df) / 2, 0.5, 0, x, regularized=True) / 2
        assert _special.t_sf(t, df) == pytest.approx(float(exact), rel=1e-12)


def test_t_quantile_fast_path_exact():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 40
    for df in (1, 1.5, 3, 10, 29, 1000, 1e7, 1e12):
        for q in (1e-12, 1e-6, 0.005, 0.025, 0.1, 0.2499):
            got = -_special.stdtrit(df, q)
            exact = mp.findroot(
                lambda t, df=df, q=q: (
                    mp.betainc(mp.mpf(df) / 2, 0.5, 0, df / (df + t**2), regularized=True) / 2 - q
                ),
                mp.mpf(got),
            )
            assert got == pytest.approx(float(exact), rel=1e-13)


def test_incomplete_beta_one_huge_parameter():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 40
    for a in (1e4, 1e7, 1e10):
        for b in (0.5, 2.5, 60):
            mean = a / (a + b)
            for frac in (0.2, 0.9, 1.0, 1.1, 3):
                y = min(0.999, (1 - mean) * frac)
                exact = mp.betainc(a, b, 0, 1 - mp.mpf(y), regularized=True)
                lo, hi = _special._ibeta_parts(a, b, 1 - y, y)
                assert lo == pytest.approx(float(exact), rel=1e-12)
                assert hi == pytest.approx(float(1 - exact), rel=1e-12)
