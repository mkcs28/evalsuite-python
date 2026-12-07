"""2.1.8: batched bootstrap from counts, one-call CRPS, and clear errors for messy inputs."""

import warnings

import numpy as np
import pytest

import evalsuite as es
from evalsuite.core.validation import items_of, labels_of, numeric
from evalsuite.stats import _resolve

rng = np.random.default_rng(7)
Y = rng.integers(0, 3, 120)
P = np.where(rng.random(120) < 0.7, Y, rng.integers(0, 3, 120))
CASES = [
    ("accuracy", {}),
    ("balanced_accuracy", {"adjusted": True}),
    ("mcc", {}),
    ("f1", {"average": "macro"}),
    ("f1", {"average": "weighted"}),
    ("precision", {"average": "micro"}),
    ("fbeta", {"beta": 2.0}),
    ("recall", {"average": "macro", "zero_division": 1}),
    ("cohen_kappa", {}),
]


def _both(fn):
    real = _resolve.MetricCall.batch_from_counts
    a = fn()
    _resolve.MetricCall.batch_from_counts = lambda self, c: None
    try:
        b = fn()
    finally:
        _resolve.MetricCall.batch_from_counts = real
    return a, b


@pytest.mark.parametrize(("name", "kw"), CASES)
@pytest.mark.parametrize("binary", [False, True])
def test_batched_bootstrap_equals_one_by_one(name, kw, binary):
    y, p = (Y % 2, P % 2) if binary else (Y, P)
    for method in ("percentile", "bca"):
        a, b = _both(lambda m=method: es.bootstrap_ci(name, y, p, n_resamples=100, random_state=3, method=m, **kw))
        assert repr(a) == repr(b)
    a, b = _both(
        lambda: es.bootstrap_ci(name, y, p, n_resamples=100, random_state=3, clusters=np.arange(120) // 4, **kw)
    )
    assert repr(a) == repr(b)


def test_batched_bootstrap_tiny_samples_and_string_labels():
    y = np.array(["a", "b", "a", "b", "a"])
    p = np.array(["a", "b", "b", "b", "a"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ("f1", "accuracy", "mcc"):
            a, b = _both(lambda n=name: _run(n, y, p))
            assert a == b


def _run(name, y, p):
    try:
        return repr(es.bootstrap_ci(name, y, p, n_resamples=100, random_state=0, pos_label="a"))
    except Exception as e:  # the same error either way
        return type(e).__name__ + str(e)


def test_batch_from_counts_declines_what_it_does_not_cover():
    call = _resolve.MetricCall(es.f1, Y, P, None, None, {"average": None})
    counts = call.batch_code_counts(rng.integers(0, 120, (3, 120)))
    assert counts is None or call.batch_from_counts(counts) is None
    call = _resolve.MetricCall(es.f1, Y, P, None, None, {"average": "binary"})
    assert call.batch_from_counts(np.ones((2, 9), dtype=np.uint64)) is None  # three classes, binary average
    call = _resolve.MetricCall(es.accuracy, Y, P, None, None, {})
    assert call.batch_from_counts(np.ones(9, dtype=np.uint64)) is None  # not a matrix of resamples


def test_crps_one_call_path_equals_general_path():
    import evalsuite.forecasting as fc

    y = rng.normal(size=50)
    e = y[:, None] + rng.normal(size=(50, 20))
    fast = es.crps(y, ensemble=e)
    saved, fc._core_mod = fc._core_mod, None
    try:
        slow = es.crps(y, ensemble=e)
    finally:
        fc._core_mod = saved
    assert fast.value == slow.value and fast.params == slow.params
    assert es.crps(y, ensemble=np.asfortranarray(e)).value == fast.value
    with pytest.raises(es.InputValidationError, match="y_true"):
        es.crps(np.r_[np.nan, y[1:]], ensemble=e)
    bad = e.copy()
    bad[3, 4] = np.inf
    with pytest.raises(es.InputValidationError, match="ensemble"):
        es.crps(y, ensemble=bad)


def test_validation_helpers():
    assert items_of((1, 2), "x") == [1, 2]
    with pytest.raises(es.InputValidationError, match="x is required"):
        items_of(None, "x")
    with pytest.raises(es.InputValidationError, match="must be a list"):
        items_of(3, "x")
    with pytest.raises(es.InputValidationError, match="single labels"):
        labels_of([[1]], "x")
    with pytest.raises(es.InputValidationError, match="x must"):
        numeric([[1, 2], [3]], "x")
    with pytest.raises(es.InputValidationError, match="found 'z'"):
        numeric([1, "z"], "x")


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: es.pinball_loss([1.0, 2.0], [1.0, 2.0], quantiles="x"), "quantiles"),
        (lambda: es.crps([1.0, 2.0], ensemble=[[1, 2], [3]]), "ensemble"),
        (lambda: es.mrr([[1, [2]]], [[1, 2]]), "document ids"),
        (lambda: es.mrr([[1]], [[1, [2]]]), "document ids"),
        (lambda: es.win_rate(None), "outcomes"),
        (lambda: es.verbosity_bias(["A"], {"a": 1}, [1]), "length_a"),
        (lambda: es.fleiss_kappa([[1, 2], [1]]), "ratings"),
        (lambda: es.krippendorff_alpha([[1.0, np.inf], [1.0, 2.0]]), "finite"),
        (lambda: es.proportion_ci("x", 10), "successes|positive"),
        (lambda: es.power_auc(None, 0.8, 0.5, prevalence=0.3), "n must"),
        (lambda: es.power_two_proportions("x", 0.5, 0.6), "n must"),
        (lambda: es.extract_json(""), "No valid JSON"),
        (lambda: es.stream_evaluate(None, y_true="y"), "chunks"),
        (lambda: es.inference_cost(10, 10, input_price=np.inf, output_price=1.0), "input_price"),
    ],
)
def test_messy_inputs_raise_clear_errors(call, match):
    with pytest.raises(es.InputValidationError, match=match):
        call()


def test_huge_float_masks_are_not_cast_to_garbage():
    with pytest.raises(es.InputValidationError, match="integer class labels"):
        es.pixel_accuracy(np.full((2, 2), 1e300), np.zeros((2, 2), int))


def test_more_messy_inputs(tmp_path):
    import evalsuite.forecasting as fc

    bad_csv = tmp_path / "x.csv"
    bad_csv.write_text('a\n"unterminated\n')
    cases = [
        (lambda: es.auto_report(str(bad_csv)), "Could not read"),
        (lambda: es.bayes_correlated_ttest([0.1, 0.2, 0.3], [0.2, 0.1, 0.3], rope=(1, 2, 3)), "rope"),
        (lambda: es.drift_report([[1, 2], [3]], [[1, 2]]), "rectangular"),
        (lambda: es.pii_leakage_rate(["a"], protected=[["x"]]), "protected"),
        (lambda: es.coverage_error([[1, 0], [1]], [[0.1, 0.2], [0.3, 0.4]]), "rectangular"),
        (lambda: es.recalibrate(["a", "b", "a"], [0.2, 0.8, 0.3]), "pos_label"),
        (lambda: es.reclassification([{}, {}], [0.1, 0.2], [0.2, 0.3]), "binary"),
        (lambda: es.time_dependent_auc([1, 2, 3, 4], [1, 1, 0, 1], [np.inf, 1, 2, 3], times=[2]), "risk"),
        (lambda: es.moverscore([np.ones((2, 3))], [np.ones((2, 4))]), "different sizes"),
        (lambda: es.keypoint_oks(np.ones((1, 4)), np.ones((1, 4)), area=[1.0]), "triples"),
        (lambda: es.power_auc(0, 0.8, 0.5, prevalence=0.3), "at least 1"),
        (lambda: es.mrr([[1]], [[1, [2]]]), "document ids"),
    ]
    for call, match in cases:
        with pytest.raises(es.InputValidationError, match=match):
            call()
    with pytest.raises(es.InputValidationError, match="file path"):
        es.auto_report({"y": rng.integers(0, 2, 60), "p": rng.random(60)}, target="y", prob="p", path=3)
    saved = fc._core_mod
    try:
        fc._core_mod = None
        assert fc._crps_small(np.ones(2), np.ones((2, 3))) is None
    finally:
        fc._core_mod = saved
