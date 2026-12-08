"""2.2.0: shared report methods, registry defaults, merged families, batched text bootstrap, upgrade housekeeping."""

import os
import time
import warnings

import numpy as np
import pytest

import evalsuite as es
from evalsuite import _update
from evalsuite.core.export import file_path
from evalsuite.stats import _resolve

rng = np.random.default_rng(220)
WORDS = [
    "the",
    "a",
    "cat",
    "dog",
    "sat",
    "on",
    "mat",
    "rug",
    "big",
    "small",
    "red",
    "blue",
    "ran",
    "jumped",
    "over",
]


def _sent() -> str:
    return " ".join(rng.choice(WORDS, int(rng.integers(1, 10))))


def _both(fn):
    real = _resolve.MetricCall.batch_values
    a = fn()
    _resolve.MetricCall.batch_values = lambda self, i: None
    try:
        b = fn()
    finally:
        _resolve.MetricCall.batch_values = real
    return repr(a), repr(b)


@pytest.mark.parametrize("name", ["bleu", "rouge_1", "rouge_2", "rouge_l", "rouge_lsum"])
@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_batched_text_bootstrap_is_identical(name, method):
    preds = [_sent() for _ in range(40)]
    refs = [[_sent(), _sent()] for _ in range(40)] if name in ("bleu", "rouge_l") else [_sent() for _ in range(40)]
    a, b = _both(lambda: es.bootstrap_ci(name, refs, preds, n_resamples=100, random_state=1, method=method))
    assert a == b


def test_batched_text_declines_other_options():
    refs, preds = [_sent() for _ in range(10)], [_sent() for _ in range(10)]
    call = _resolve.MetricCall(es.rouge_l, refs, preds, None, None, {"average": None})
    assert call.batch_values(np.zeros((2, 10), dtype=np.int64)) is None
    call = _resolve.MetricCall(es.chrf, refs, preds, None, None, {})
    assert call.batch_values(np.zeros((2, 10), dtype=np.int64)) is None


def test_merged_families_keep_their_identity():
    for fn, name in ((es.precision, "precision"), (es.f1, "f1"), (es.rouge_lsum, "rouge_lsum"), (es.iou, "iou")):
        assert fn.__name__ == fn.__qualname__ == name and fn.__doc__
    assert es.metric_info("classification.npv").name == "Negative predictive value"
    with pytest.raises(es.InputValidationError):
        es.dice(np.zeros((2, 2), int), np.zeros((2, 2), int), num_classes=0)


def test_report_mixins():
    r = es.calibration_report([0, 1] * 30, np.linspace(0.05, 0.95, 60))
    assert repr(r) == r.summary() and r._repr_html_() == r.to_html()
    assert r.to_json().startswith("{")
    dq = es.data_issues({"a": [1, 1, 2], "b": [1, 1, 3]})
    assert dq.to_html().startswith("<") and dq.to_json().startswith("{")


def test_file_paths_are_checked(tmp_path):
    assert file_path(tmp_path / "x.md") == str(tmp_path / "x.md")
    for bad in (3, None, b"x", ""):
        with pytest.raises(es.InputValidationError, match="path"):
            file_path(bad)
    with pytest.raises(es.InputValidationError, match="file path"):
        es.html_report(es.evaluate([0, 1] * 5, [0, 1] * 5), path=3)
    with pytest.raises(es.InputValidationError, match="title"):
        es.html_report(es.evaluate([0, 1] * 5, [0, 1] * 5), title=3)
    with pytest.raises(es.InputValidationError, match="op must be"):
        es.assert_metric(es.evaluate([0, 1] * 5, [0, 1] * 5), "accuracy", "=>", 0.5)


def test_evaluate_notes():
    small = es.evaluate([0, 1, 0, 1, 1, 2], [0, 1, 1, 1, 0, 2])
    notes = small.metadata["notes"]
    assert any("Small test set" in n for n in notes) and any("Few true examples" in n for n in notes)
    assert "Note:" in small.summary()
    big = es.evaluate(rng.integers(0, 2, 200), rng.integers(0, 2, 200))
    assert big.metadata["notes"] == ()
    reg = es.evaluate([1.0, 2.0, 3.0], [1.0, 2.5, 3.0])
    assert any("Small test set" in n for n in reg.metadata["notes"])


def test_after_version_change(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALSUITE_CACHE", str(tmp_path))
    monkeypatch.setenv("EVALSUITE_NO_UPDATE_CHECK", "1")
    from evalsuite.cache import cache_dir

    cache_dir(create=True)
    (tmp_path / "answers.v2.1.8.json").write_text("old")
    (tmp_path / "keep.json").write_text("keep")
    (tmp_path / ".trash-1").mkdir()
    _update._write_cache({"latest": "1.0.0", "notified": time.time(), "checked": time.time()})
    assert _update._version_changed(str(tmp_path))
    monkeypatch.setattr(_update, "_other_installs", lambda: ["0.9 at /old"])
    removed = _update.after_version_change()
    assert sorted(removed) == [".trash-1", "answers.v2.1.8.json"]
    assert (tmp_path / "keep.json").exists() and not _update._version_changed(str(tmp_path))
    assert "latest" not in _update._read_cache()
    monkeypatch.setenv("EVALSUITE_CACHE_AUTO_CLEAN", "0")
    assert _update.after_version_change() == []


def test_after_version_change_touches_only_its_own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALSUITE_CACHE", str(tmp_path))
    (tmp_path / "x.v1.0.0.json").write_text("not ours")
    assert _update.after_version_change() == [] and (tmp_path / "x.v1.0.0.json").exists()
    assert isinstance(_update._other_installs(), list)


def test_metrics_suite_from_source(monkeypatch):
    from evalsuite import benchmarks

    assert callable(benchmarks._metric_cases_from_source())
    monkeypatch.setattr(os.path, "isfile", lambda p: False)
    with pytest.raises(es.InputValidationError, match="source checkout"):
        benchmarks._metric_cases_from_source()


def test_surface_distances_small_and_large_agree_with_the_python_path():
    from evalsuite.vision import segmentation as seg

    yy, xx = np.mgrid[:300, :300]
    a = ((yy - 150) ** 2 + (xx - 150) ** 2 < 90**2).astype(int)
    b = np.roll(a, 4, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fast = es.average_surface_distance(a, b, labels=[1]).value
        saved, seg.core = seg.core, None
        try:
            slow = es.average_surface_distance(a, b, labels=[1]).value
        finally:
            seg.core = saved
    assert fast == slow
    assert os.environ.get("EVALSUITE_PURE_PYTHON", "0") in ("0", "1", "")


def test_clean_in_background_after_an_upgrade(tmp_path, monkeypatch):
    from evalsuite.cache import cache_dir

    monkeypatch.setenv("EVALSUITE_CACHE", str(tmp_path))
    cache_dir(create=True)
    ran = []

    class Now:
        def __init__(self, target, **kw):
            self.target = target

        def start(self):
            ran.append(True)
            self.target()

    monkeypatch.setattr(_update.threading, "Thread", Now)
    monkeypatch.setattr(_update, "_other_installs", lambda: [])
    _update._clean_in_background()
    assert ran and not _update._version_changed(str(tmp_path))
    (tmp_path / ".version").unlink()
    assert _update._version_changed(str(tmp_path))
    monkeypatch.setattr(_update, "_other_installs", lambda: 1 / 0)  # any failure: swallowed
    assert isinstance(_update.after_version_change(), list)


def test_other_options_and_undefined_notes():
    refs, preds = [_sent() for _ in range(10)], [_sent() for _ in range(10)]
    call = _resolve.MetricCall(es.bleu, refs, preds, None, None, {"bad": 1})
    assert call.batch_values(np.zeros((2, 10), dtype=np.int64)) is None
    call = _resolve.MetricCall(es.rouge_1, refs, preds, None, None, {"measure": "nope"})
    assert call.batch_values(np.zeros((2, 10), dtype=np.int64)) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = es.evaluate([0, 1] * 20, [0, 0] * 20, metrics=["accuracy", "precision"], zero_division=np.nan)
    assert isinstance(r.metadata["notes"], tuple)
