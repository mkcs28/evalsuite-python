"""Failure analysis (evalsuite.failure)."""

from pathlib import Path

import numpy as np
import pytest

import evalsuite as es
from evalsuite.failure import FailureTable

rng = np.random.default_rng(3)
N = 400
Y = rng.integers(0, 3, N)
P = np.where(rng.random(N) < 0.75, Y, rng.integers(0, 3, N))
PROB = rng.dirichlet(np.ones(3) * 0.6, N)
PROB[np.arange(N), P] += 1
PROB /= PROB.sum(axis=1, keepdims=True)
G = rng.choice(["a", "b", "c"], N)


def test_top_confusions_counts_match_the_confusion_matrix():
    t = es.top_confusions(Y, P, k=100)
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (Y, P), 1)
    for row in t.rows:
        assert row[2] == cm[row[0], row[1]]
    assert sum(t.column("count")) == N - np.trace(cm)
    assert abs(sum(t.column("share")) - 1) < 1e-12
    counts = t.column("count")
    assert counts == sorted(counts, reverse=True)
    assert es.top_confusions([1, 2], [1, 2]).notes == ("No mistakes.",)
    s = es.top_confusions(["cat", "dog", "cat"], ["dog", "dog", "cat"], labels=["cat", "dog", "bird"])
    assert s[0] == {"true": "cat", "predicted": "dog", "count": 1, "rate": 0.5, "share": 1.0}


def test_confident_mistakes_and_label_errors():
    cm = es.confident_mistakes(Y, PROB, k=5)
    conf = cm.column("confidence")
    assert conf == sorted(conf, reverse=True) and len(cm) == 5
    for idx, true, pred, c, pt in cm.rows:
        assert pred != true and PROB[idx].argmax() == pred and c == PROB[idx, pred] and pt == PROB[idx, true]
    le = es.likely_label_errors(Y, PROB)
    margins = le.column("margin")
    assert margins == sorted(margins, reverse=True) and all(m > 0 for m in margins)
    assert set(le.params["thresholds"]) == {"0", "1", "2"}
    yb, pb = rng.integers(0, 2, 100), rng.random(100)
    assert len(es.confident_mistakes(yb, pb, k=3)) == 3
    assert len(es.likely_label_errors(yb, pb, k=2)) <= 2


def test_error_breakdown():
    y = rng.normal(size=300)
    p = y + rng.normal(size=300) * (1 + 2 * (y > 1))
    p[7] += 50
    t = es.error_breakdown(y, p, bins=3)
    assert sum(t.column("n")) == 300 and len(t) == 3
    assert t.params["outliers"][0] == 7
    by = es.error_breakdown(y, p, by=np.where(y > 1, "high", "low"))
    assert set(by.column("group")) == {"high", "low"}
    with pytest.raises(es.InputValidationError):
        es.error_breakdown([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(es.InputValidationError):
        es.error_breakdown([1.0, 2.0], [1.0, 2.0], by=[1])


def test_worst_group_any_metric_and_direction():
    w = es.worst_group("accuracy", Y, P, groups=G)
    vals = w.column("accuracy")
    assert vals == sorted(vals) and w.params["worst"] == w.rows[0][0]
    for g, n, v in w.rows:
        assert v == es.accuracy(Y[g == G], P[g == G]).value and n == int((g == G).sum())
    m = es.worst_group(es.mae, rng.normal(size=N), rng.normal(size=N), groups=G)
    assert m.column("mae") == sorted(m.column("mae"), reverse=True) and m.params["higher_is_better"] is False
    tiny = es.worst_group("accuracy", Y, P, groups=G, min_size=10_000)
    assert len(tiny) == 0
    with pytest.raises(es.InputValidationError):
        es.worst_group("accuracy", Y, P, groups=G[:5])


def test_failure_report_sections_and_exports(tmp_path):
    age = rng.integers(20, 80, N)
    p = P.copy()
    p[(age > 65) & (rng.random(N) < 0.7)] = 0
    r = es.failure_report(Y, p, y_prob=PROB, groups=G, features={"age": age}, k=3)
    titles = [s.title for s in r.sections]
    assert titles[:3] == ["Top confusions", "Confident mistakes", "Likely label errors"]
    assert any(t.startswith("Failing slices") for t in titles) and r["Top"].title == "Top confusions"
    with pytest.raises(KeyError):
        r["nothing"]
    assert "Failure report" in repr(r) and r.to_json().startswith("{") and "<" in r.to_html()
    path = r.save(tmp_path / "f.md")
    assert Path(path).read_text(encoding="utf-8").startswith("## Failure report")
    reg = es.failure_report(rng.normal(size=200), rng.normal(size=200), groups=rng.choice(["x", "y"], 200))
    assert reg.params["task"] == "regression"
    assert [s.title for s in reg.sections][:2] == ["Error breakdown", "Error breakdown by group"]
    with pytest.raises(es.InputValidationError):
        es.failure_report(Y)


def test_failure_table_basics():
    t = FailureTable("T", ("a", "b"), ((1, float("nan")),), ("note",))
    assert len(t) == 1 and t[0] == {"a": 1, "b": t.rows[0][1]} and "nan" in t.summary()
    assert t.to_dict()["rows"] == [{"a": 1, "b": None}]
    assert "None found." in FailureTable("E", ("a",), ()).to_markdown()
    assert "none found" in FailureTable("E", ("a",), ()).summary()
    with pytest.raises(es.InputValidationError):
        t.column("zzz")
    assert list(t.to_dataframe().columns) == ["a", "b"]


@pytest.mark.parametrize(
    "call",
    [
        lambda: es.confident_mistakes([0, 1, 2], [0.1, 0.2, 0.3]),
        lambda: es.confident_mistakes([0, 1], [[0.5, 0.5, 0.0]] * 3),
        lambda: es.confident_mistakes([0, 1], [[1.5, -0.5]] * 2),
        lambda: es.top_confusions([0, 1], [0]),
        lambda: es.top_confusions([0, "a"], [0, 1]),
        lambda: es.top_confusions([0, 1], [0, 2], labels=[0, 1]),
        lambda: es.likely_label_errors([0, 1], [[0.5, 0.5]] * 2, labels=[0]),
    ],
)
def test_bad_inputs(call):
    with pytest.raises(es.InputValidationError):
        call()


def test_worst_group_checks_lengths():
    with pytest.raises(es.InputValidationError, match="y_pred"):
        es.worst_group("accuracy", Y, P[:5], groups=G)
    with pytest.raises(es.InputValidationError, match="y_prob"):
        es.worst_group("roc_auc", Y % 2, groups=G, y_prob=np.ones(3))
