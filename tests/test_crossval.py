import numpy as np
import pytest
import scipy.stats as st

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError

rng = np.random.default_rng(1)
A = rng.normal(0.85, 0.02, 10)
B = A - rng.normal(0.01, 0.015, 10)


def test_summary_uncorrected_matches_scipy():
    s = es.cv_summary(A)
    lo, hi = st.t.interval(0.95, 9, loc=A.mean(), scale=A.std(ddof=1) / np.sqrt(10))
    assert s.low == pytest.approx(lo, abs=1e-12) and s.high == pytest.approx(hi, abs=1e-12)
    assert not s.corrected and "uncorrected" in s.summary()


def test_summary_corrected_wider():
    c = es.cv_summary(A, n_train=900, n_test=100)
    u = es.cv_summary(A)
    assert c.corrected and (c.high - c.low) > (u.high - u.low)
    assert c.to_dict()["n_folds"] == 10 and "<p>" in c.to_html()


def test_compare_matches_hand_and_scipy():
    c = es.cv_compare(A, B, n_train=900, n_test=100, names=("new", "old"))
    d = A - B
    t = d.mean() / np.sqrt(np.var(d, ddof=1) * (0.1 + 100 / 900))
    assert c.t == pytest.approx(t, abs=1e-12)
    assert c.p_value == pytest.approx(2 * st.t.sf(abs(t), 9), abs=1e-12)
    u = es.cv_compare(A, B)
    r = st.ttest_rel(A, B)
    assert u.t == pytest.approx(r.statistic, abs=1e-12) and u.p_value == pytest.approx(r.pvalue, abs=1e-12)
    assert "new" in c.summary() and c.to_dict()["verdict"] and "<p>" in c.to_html()


def test_compare_verdicts_and_degenerate():
    big = es.cv_compare(A + 0.1, A + rng.normal(0, 0.001, 10), names=("x", "y"))
    assert big.p_value < 0.05 and big.verdict().startswith("x")
    rev = es.cv_compare(A, A + 0.1 + rng.normal(0, 0.001, 10), names=("x", "y"))
    assert rev.verdict().startswith("y")
    same = es.cv_compare(A, A)
    assert same.t == 0 and same.p_value == 1 and same.low == same.high == 0
    shift = es.cv_compare([1.0, 2.0, 3.0], [0.5, 1.5, 2.5])
    assert shift.t == np.inf and shift.p_value == 0


def test_repeated_kfold_2d():
    m = rng.normal(0.8, 0.02, (5, 10))
    assert es.cv_summary(m, n_train=90, n_test=10).n_folds == 50


@pytest.mark.parametrize(
    "call",
    [
        lambda: es.cv_summary([0.5]),
        lambda: es.cv_summary([0.5, np.nan]),
        lambda: es.cv_summary(A, n_train=10),
        lambda: es.cv_summary(A, n_train=0, n_test=1),
        lambda: es.cv_summary(A, n_train=True, n_test=1),
        lambda: es.cv_summary(A, level=1.5),
        lambda: es.cv_compare(A, B[:5]),
        lambda: es.cv_compare(A, B, names=("a",)),
        lambda: es.cv_compare(A, B, names=("a", 1)),
    ],
)
def test_bad_inputs(call):
    with pytest.raises(InputValidationError):
        call()


def test_no_clear_difference_verdict():
    c = es.cv_compare([0.8, 0.82, 0.79, 0.81], [0.81, 0.8, 0.8, 0.8])
    assert c.verdict().startswith("No clear difference")


def test_small_error_paths_for_coverage():
    from evalsuite.classification import metrics as cm
    from evalsuite.text import retrieval

    with pytest.raises(InputValidationError):
        retrieval._queries([{"a"}], [[["a"], "b"]])
    with pytest.raises(InputValidationError):
        retrieval._queries([{"a"}], ["ab"])
    with pytest.raises(InputValidationError):
        retrieval._queries([{"a"}], [])
    with pytest.raises(InputValidationError):
        cm.calibration_curve([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.3], n_bins=0)
