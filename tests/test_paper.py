import math

import pytest

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError


def _t(**kw):
    ci = es.cv_summary([0.8, 0.82, 0.81, 0.79], n_train=90, n_test=10)
    res = {
        "base": {"AUC": (0.80, 0.78, 0.82), "Brier": 0.20},
        "new_model": {"AUC": ci, "Brier": 0.15, "Acc": 0.9},
    }
    return es.paper_table(
        res, p_values={"new_model": {"AUC": 0.01, "Brier": 0.3}}, baseline="base", lower_is_better=("Brier",), **kw
    )


def test_formats():
    t = _t()
    md = t.to_markdown()
    assert "**0.15" in md and "\\*" in md and "–" in md and "Brackets" in md
    tex = t.to_latex(caption="Results", label="tab:r")
    assert r"\textbf{0.150}" in tex and "$^{*}$" in tex and r"new\_model" in tex and r"\label{tab:r}" in tex
    h = t.to_html()
    assert "<b>" in h and "*</td>" in h
    csv = t.to_csv()
    assert csv.splitlines()[0].startswith("model,AUC,AUC_low")
    assert t.summary() == md and t.to_dict()["baseline"] == "base"


def test_metric_result_and_order(tmp_path):
    acc = es.accuracy([0, 1, 1], [0, 1, 0])
    t = es.paper_table({"a": {"x": acc, "y": 1}, "b": {"x": 0.1, "y": float("nan")}}, metrics=("y", "x"))
    assert t.metrics == ("y", "x") and t.cells["a"]["x"][0] == pytest.approx(2 / 3)
    assert "Best" in t.to_markdown() and "*" not in t.to_markdown().split("\n\n")[1]
    assert t._best("y") == 1
    nan_only = es.paper_table({"a": {"z": math.nan}})
    assert nan_only._best("z") is None
    p = tmp_path / "t.csv"
    t.to_csv(str(p))
    assert p.read_text().startswith("model")


@pytest.mark.parametrize(
    "kw",
    [
        {"results": {}},
        {"results": {"a": 1}},
        {"results": {"a": {"x": "bad"}}},
        {"results": {"a": {"x": ("a", 1, 2)}}},
        {"results": {"a": {"x": True}}},
        {"results": {"a": {"x": 1}}, "alpha": 2},
        {"results": {"a": {"x": 1}}, "baseline": "zz"},
        {"results": {"a": {"x": 1}}, "metrics": ("q",)},
        {"results": {"a": {"x": 1}}, "p_values": {"a": {"x": 3}}},
        {"results": {"a": {"x": 1}}, "lower_is_better": "x"},
        {"results": {"a": {"x": 1}}, "metrics": (["x"],)},
    ],
)
def test_bad(kw):
    with pytest.raises(InputValidationError):
        es.paper_table(**kw)


def test_lower_none_is_empty():
    assert es.paper_table({"a": {"x": 1}}, lower_is_better=None).higher_is_better == {"x": True}
