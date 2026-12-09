"""compare(): the plain-English verdict."""

import numpy as np

import evalsuite as es

rng = np.random.default_rng(5)
Y = rng.integers(0, 2, 300)
A = np.where(rng.random(300) < 0.75, Y, 1 - Y)
B = np.where(rng.random(300) < 0.9, Y, 1 - Y)


def test_clear_winner():
    r = es.compare(Y, {"A": A, "B": B}, random_state=0)
    v = r.verdict()
    assert v[-1] == "Overall: B is ahead; A clearly behind on at least one metric."
    assert any(line.startswith("B is better than A on accuracy (+") for line in v)
    assert "Verdict" in r.summary() and r.to_dict()["verdict"] == v


def test_no_difference_and_lower_is_better():
    r = es.compare(Y, {"A": A, "A2": A.copy()}, random_state=0)
    assert r.verdict()[-1] == "Overall: no model is clearly better than another on this test set."
    y = rng.normal(size=300)
    reg = es.compare(y, {"X": y + rng.normal(size=300), "Y": y + rng.normal(size=300) * 0.4}, random_state=0)
    assert any(line.startswith("Y is better than X on mae (-") for line in reg.verdict())
    assert reg.verdict()[-1].startswith("Overall: Y is ahead")


def test_three_models_ties_at_the_top():
    c = np.where(rng.random(300) < 0.9, Y, 1 - Y)
    r = es.compare(Y, {"A": A, "B": B, "C": c}, random_state=0, metrics=["accuracy"])
    last = r.verdict()[-1]
    assert "A clearly behind" in last and "B" in last and "C" in last
