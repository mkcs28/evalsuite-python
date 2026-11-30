"""2.1.0: statistics, clinical, LLM, data quality, vision, ease of use, workflow and engine additions."""

from __future__ import annotations

import io
import json
import sys
import types

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError, OptionalDependencyError


def _formats(r):
    assert isinstance(r.summary(), str) and isinstance(repr(r), str)
    json.loads(r.to_json())
    assert isinstance(r.to_markdown(), str)
    assert "<" in r.to_html() and "<" in r._repr_html_()
    return r.to_dict()


def _binary(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, n), 0.01, 0.99)
    return y, p


# ------------------------------------------------------------------------------------------------ statistics


def test_sample_size_sensitivity_specificity():
    r = es.sample_size_sensitivity_specificity(prevalence=0.1, half_width=0.05, sensitivity=0.9, specificity=0.85)
    assert r.n == 1383  # Buderer (1996), published worked example
    assert es.sample_size_sensitivity_specificity(prevalence=0.5, half_width=0.1, specificity=0.9).n > 0
    for kw in (
        {"prevalence": 0.1, "half_width": 0.05},
        {"prevalence": 0.1, "half_width": 0.6, "sensitivity": 0.9},
    ):
        with pytest.raises(InputValidationError):
            es.sample_size_sensitivity_specificity(**kw)


def test_clustered_comparison():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(0)
    n = 600
    g = np.repeat(np.arange(100), 6)
    y = rng.integers(0, 2, n)
    a = np.where(rng.random(n) < 0.9, y, 1 - y)
    b = np.where(rng.random(n) < 0.7, y, 1 - y)
    r = es.clustered_comparison(y, {"a": a, "b": b}, g)
    assert r.rows[0]["estimate"] < 1 and r.rows[0]["p_value"] < 0.05
    _formats(r)
    yr = rng.normal(size=n)
    m = es.clustered_comparison(
        yr, {"a": yr + rng.normal(0, 1, n), "b": yr + rng.normal(0, 1.3, n)}, g, outcome="error", method="mixed"
    )
    assert m.rows[0]["estimate"] > 0
    for kw in ({"outcome": "x"}, {"method": "x"}, {"method": "mixed"}, {"reference": "zz"}, {"level": 2}):
        with pytest.raises(InputValidationError):
            es.clustered_comparison(y, {"a": a, "b": b}, g, **kw)
    with pytest.raises(InputValidationError):
        es.clustered_comparison(y, {"a": a}, g)
    with pytest.raises(InputValidationError):
        es.clustered_comparison(y, {"a": a, "b": b[:5]}, g)
    with pytest.raises(InputValidationError):
        es.clustered_comparison(y, {"a": a, "b": b}, np.zeros(n))


def test_clustered_comparison_needs_statsmodels(monkeypatch):
    monkeypatch.setitem(sys.modules, "statsmodels", None)
    monkeypatch.setitem(sys.modules, "statsmodels.api", None)
    with pytest.raises(OptionalDependencyError):
        es.clustered_comparison([0, 1], {"a": [0, 1], "b": [1, 1]}, [0, 1])


def test_compare_correction_scope():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    pr = {m: np.where(rng.random(300) < q, y, 1 - y) for m, q in (("a", 0.8), ("b", 0.75), ("c", 0.7))}
    a = es.compare(y, pr, metrics=["accuracy", "f1"], random_state=0, n_resamples=200)
    b = es.compare(y, pr, metrics=["accuracy", "f1"], random_state=0, n_resamples=200, correction_scope="all")
    assert all(z["p_adjusted"] >= x["p_adjusted"] - 1e-12 for x, z in zip(a.tests, b.tests))
    with pytest.raises(InputValidationError):
        es.compare(y, pr, correction_scope="bad")


def test_conformal_risk_control_and_multilabel():
    rng = np.random.default_rng(0)
    n, L = 800, 6
    Y = (rng.random((2 * n, L)) < 0.3).astype(int)
    P = np.clip(0.35 * Y + 0.6 * rng.random((2 * n, L)), 0, 1)
    r = es.conformal_multilabel(Y[:n], P[:n], P[n:], alpha=0.1, y_test=Y[n:])
    assert r.coverage is not None and r.coverage["coverage"] > 0.85
    _formats(r)
    lam = np.linspace(0, 1, 11)
    losses = np.clip(1 - lam[None, :] - 0.1 * rng.random((200, 11)), 0, 1)
    rc = es.conformal_risk_control(losses, lam, alpha=0.2, losses_test=losses)
    assert rc.test_risk is not None and rc.lambda_hat <= 1
    _formats(rc)
    bad = [
        lambda: es.conformal_risk_control(losses[:, :3], lam),
        lambda: es.conformal_risk_control(losses, lam, alpha=2),
        lambda: es.conformal_risk_control(losses * 3, lam),
        lambda: es.conformal_risk_control(losses, lam[::-1]),
        lambda: es.conformal_risk_control(np.ones((5, 11)), lam, alpha=0.1),
        lambda: es.conformal_risk_control(losses, lam, losses_test=losses[:, :2]),
        lambda: es.conformal_multilabel(Y[:n], P[:n, :2], P[n:]),
        lambda: es.conformal_multilabel(Y[:n] * 2, P[:n], P[n:]),
        lambda: es.conformal_multilabel(Y[:n], P[:n] * 2, P[n:]),
        lambda: es.conformal_multilabel(np.zeros((5, L)), P[:5], P[n:]),
        lambda: es.conformal_multilabel(Y[:n], P[:n], P[n:], y_test=Y[:3]),
    ]
    for call in bad:
        with pytest.raises(InputValidationError):
            call()


def test_adaptive_conformal():
    rng = np.random.default_rng(0)
    y = rng.normal(0, np.where(np.arange(3000) < 1500, 1.0, 3.0))
    r = es.adaptive_conformal(y, np.zeros_like(y), alpha=0.1, gamma=0.01, warmup=200, window=500)
    assert 0.86 < r.coverage["coverage"] < 0.94
    _formats(r)
    for kw in ({"warmup": 0}, {"warmup": 5000}, {"alpha": 2}, {"gamma": 0}, {"window": 0}):
        with pytest.raises(InputValidationError):
            es.adaptive_conformal(y, np.zeros_like(y), **kw)
    with pytest.raises(InputValidationError):
        es.adaptive_conformal(y, y[:10])
    # a large gamma pushes alpha_t outside (0, 1); both edges are handled
    assert es.adaptive_conformal(y[:400], np.zeros(400), alpha=0.5, gamma=2.0, warmup=20).lower.size == 380


# ------------------------------------------------------------------------------------------------ clinical


def test_decision_curve_intervals():
    y, pa = _binary(1000)
    pb = np.clip(pa + np.random.default_rng(1).normal(0, 0.1, 1000), 0.01, 0.99)
    d = es.decision_curve(y, {"a": pa, "b": pb}, n_resamples=200)
    assert np.all(d.ci_low["a"] <= d.net_benefit["a"] + 1e-12)
    assert "b - a" in d.differences
    d.to_dataframe()
    json.loads(d.to_json())
    assert es.decision_curve(y, pa).ci_low is None
    for kw in ({"n_resamples": 10}, {"n_resamples": 200, "level": 3}):
        with pytest.raises(InputValidationError):
            es.decision_curve(y, pa, **kw)


def test_survival_intervals_and_calibration():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=n)
    T = rng.exponential(np.exp(-x))
    C = rng.exponential(2, n)
    t, e = np.minimum(T, C), T <= C
    r = es.time_dependent_auc(t, e, x, [0.5, 1.0], n_resamples=100)
    assert r.params["ci_low"] <= r.value <= r.params["ci_high"]
    surv = np.column_stack([np.exp(-q * np.exp(x)) for q in (0.5, 1.0)])
    for fn in (es.brier_score_survival, es.integrated_brier_score):
        b = fn(
            t,
            e,
            surv if fn is es.integrated_brier_score else surv[:, 1],
            [0.5, 1.0] if fn is es.integrated_brier_score else 1.0,
            n_resamples=100,
        )
        assert "ci_low" in b.params
    with pytest.raises(InputValidationError):
        es.time_dependent_auc(t, e, x, [1.0], n_resamples=5)
    with pytest.raises(InputValidationError):
        es.time_dependent_auc(t, e, x, [1.0], n_resamples=100, level=2)
    c = es.survival_calibration(t, e, np.exp(-np.exp(x)), 1.0)
    assert 0.7 < c.oe_ratio < 1.3
    _formats(c)
    for args in (
        (np.exp(-np.exp(x))[:5], 1.0),
        (np.exp(-np.exp(x)) * 2, 1.0),
        (np.exp(-np.exp(x)), -1.0),
        (np.ones(n), 1.0),
    ):
        with pytest.raises(InputValidationError):
            es.survival_calibration(t, e, *args)
    with pytest.raises(InputValidationError):
        es.survival_calibration(t, e, np.exp(-np.exp(x)), 1.0, n_groups=1)
    with pytest.raises(InputValidationError):
        es.survival_calibration(t, e, np.exp(-np.exp(x)), 1.0, level=0)


def test_find_failing_slices():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "site": rng.choice(list("ABC"), n),
            "bmi": np.where(rng.random(n) < 0.05, np.nan, rng.normal(27, 4, n)),
        }
    )
    y = rng.integers(0, 2, n)
    bad = ((df.site == "C") & (df.age > 70)).to_numpy()
    pred = np.where(rng.random(n) < np.where(bad, 0.55, 0.9), y, 1 - y)
    r = es.find_failing_slices(y, pred, features=df)
    assert r.failing and "site = C" in r.failing[0]["slice"]
    _formats(r)
    r.to_dataframe()
    assert es.find_failing_slices(y, pred, features={"site": df.site.to_numpy()}, max_order=1).n_examined == 3
    _, p = _binary(n)
    assert es.find_failing_slices(y, y_prob=p, features=df, loss="log_loss").loss == "log_loss"
    yr = rng.normal(size=n)
    assert es.find_failing_slices(yr, yr + rng.normal(size=n), features=df, loss="squared").loss == "squared"
    assert es.find_failing_slices(y, features=df, losses=rng.random(n)).loss == "custom loss"
    bads = [
        dict(features=df, max_order=3),
        dict(features=df, min_size=1),
        dict(features=df, alpha=2),
        dict(features={}),
        dict(features=[1, 2]),
        dict(features={"a": np.arange(5)}),
        dict(features=df, min_size=n),
    ]
    for kw in bads:
        with pytest.raises(InputValidationError):
            es.find_failing_slices(y, pred, **kw)
    for kw in (dict(y_prob=p[:5]), dict(y_prob=p * 2), dict(y_prob=p, loss="absolute"), dict(loss="nope")):
        with pytest.raises(InputValidationError):
            es.per_example_loss(y, pred, **kw)
    for call in (
        lambda: es.per_example_loss([], [1]),
        lambda: es.per_example_loss(y),
        lambda: es.per_example_loss(y, pred[:3]),
        lambda: es.per_example_loss(y, pred, loss="brier"),
        lambda: es.per_example_loss(rng.integers(0, 3, n), y_prob=p),
    ):
        with pytest.raises(InputValidationError):
            call()
    assert es.per_example_loss(y, y_prob=np.column_stack([1 - p, p])).shape == (n,)


@pytest.mark.parametrize("standard", ["tripod-llm", "decide-ai"])
def test_new_checklists(standard):
    y, p = _binary(300)
    card = es.report_card(y, p, standard=standard, n_resamples=100, random_state=0)
    assert any(i["covered"] for i in card.checklist) and any(not i["covered"] for i in card.checklist)
    with pytest.raises(InputValidationError):
        es.report_card(y, p, standard="nope")


# ------------------------------------------------------------------------------------------------ LLM


def test_bradley_terry_intervals():
    rng = np.random.default_rng(0)
    strength = {"a": 1.0, "b": 0.3, "c": -0.4}
    names = list(strength)
    rows = []
    for _ in range(600):
        i, j = rng.choice(3, 2, replace=False)
        pr = 1 / (1 + np.exp(-(strength[names[i]] - strength[names[j]])))
        rows.append((names[i], names[j], "win" if rng.random() < pr else "loss"))
    b = es.bradley_terry(rows, n_resamples=200, scale="elo")
    assert all(lo <= v <= hi for lo, v, hi in zip(b.params["ci_low"], b.value, b.params["ci_high"]))
    assert np.array_equal(es.bradley_terry(rows, scale="elo").value, b.value)
    with pytest.raises(InputValidationError):
        es.bradley_terry(rows, n_resamples=5)
    with pytest.raises(InputValidationError):
        es.bradley_terry(rows, n_resamples=200, level=1.5)


def _fake_openai(seen):
    ns = types.SimpleNamespace

    class OpenAI:
        def __init__(self, base_url=None, api_key=None):
            seen.update(url=base_url, key=api_key)
            self.chat = ns(
                completions=ns(
                    create=lambda **kw: ns(
                        choices=[ns(message=ns(content="ok"))], usage=ns(prompt_tokens=1, completion_tokens=2)
                    )
                )
            )

    return ns(OpenAI=OpenAI)


def test_run_model_new_providers(monkeypatch):
    seen = {}
    monkeypatch.setitem(sys.modules, "openai", _fake_openai(seen))
    assert es.run_model(["x"], "ollama:llama3", cache=False)[0]["prediction"] == "ok"
    assert seen["url"].startswith("http://localhost:11434")
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(InputValidationError, match="MISTRAL_API_KEY"):
        es.run_model(["x"], "mistral:small", cache=False)
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    es.run_model(["x"], "mistral:small", cache=False)
    assert seen["url"].startswith("https://api.mistral.ai")
    with pytest.raises(InputValidationError):
        es.run_model(["x"], "compatible:m", cache=False)
    es.run_model(["x"], "compatible:m", base_url="http://h:1/v1", cache=False)
    assert seen["url"] == "http://h:1/v1"
    es.run_model(["x"], "openai:gpt", base_url="http://h:2/v1", cache=False)
    with pytest.raises(InputValidationError):
        es.run_model(["x"], "weird:m")
    ns = types.SimpleNamespace
    cfg = {}

    class Client:
        def __init__(self):
            self.models = ns(
                generate_content=lambda **kw: (
                    cfg.update(kw),
                    ns(text="g", usage_metadata=ns(prompt_token_count=3, candidates_token_count=4)),
                )[1]
            )

    google = types.ModuleType("google")
    google.genai = ns(Client=Client)
    monkeypatch.setitem(sys.modules, "google", google)
    out = es.run_model(["x"], "gemini:flash", system="s", max_tokens=5, cache=False)[0]
    assert out["prediction"] == "g" and cfg["config"]["max_output_tokens"] == 5
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    with pytest.raises(OptionalDependencyError):
        es.run_model(["y"], "gemini:flash", cache=False)


def test_run_model_retry_policy(monkeypatch):
    monkeypatch.setattr("evalsuite.llm_eval.time.sleep", lambda s: None)
    ns = types.SimpleNamespace

    class HTTPError(Exception):
        def __init__(self, code, ra=None):
            super().__init__(f"code {code}")
            self.status_code = code
            self.response = ns(headers={"retry-after": ra} if ra else {})

    calls = []

    def auth(p):
        calls.append(1)
        raise HTTPError(401)

    out = es.run_model(["x"], auth, cache=False, retries=3)
    assert len(calls) == 1 and "401" in out[0]["error"]
    n = {"i": 0}

    def limited(p):
        n["i"] += 1
        if n["i"] < 3:
            raise HTTPError(429, "0.01" if n["i"] == 1 else None)
        return "done"

    assert es.run_model(["x"], limited, cache=False)[0]["prediction"] == "done"

    class RateLimitError(Exception):
        pass

    from evalsuite import llm_eval as llm

    assert llm._rate_limited(RateLimitError()) and llm._backoff(0, RateLimitError()) > 0
    assert llm._permanent(type("AuthenticationError", (Exception,), {})())
    assert llm._status(ns(response=ns(status_code=503))) == 503
    assert llm._retry_after(ns(response=ns(headers={"retry-after": "x"}))) is None


def test_run_model_repairs_damaged_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALSUITE_CACHE", str(tmp_path))

    def f(p):
        return "fresh"

    f.cacheable = True
    es.run_model(["y"], f)
    path = next(tmp_path.rglob("*.json"))
    for bad in ('{"prediction": "tru', "[]", '{"id": 1}'):
        path.write_text(bad)
        r = es.run_model(["y"], f)[0]
        assert r["prediction"] == "fresh" and not r["cached"]
    assert es.run_model(["y"], f)[0]["cached"]
    assert not list(tmp_path.rglob("*.tmp"))


# ------------------------------------------------------------------------------------------------ data quality


def test_data_issues():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "pid": rng.integers(0, 350, n),
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": np.ones(n),
            "note": [f"text number {i % 30} about the knee" for i in range(n)],
            "y": rng.integers(0, 2, n),
        }
    )
    df.loc[5] = df.loc[4]
    df.loc[7, ["a", "b", "note"]] = df.loc[6, ["a", "b", "note"]]
    df.loc[7, "y"] = 1 - df.loc[6, "y"]
    df.loc[7, "pid"] = df.loc[6, "pid"]
    df.loc[11, "a"] = 40.0
    df["mix"] = pd.Series([1, "x"] + [2] * (n - 2), dtype=object)
    df["m"] = np.where(np.arange(n) < 300, np.nan, 1.0)
    r = es.data_issues(df, target="y", id_column="pid", text_columns=["note"])
    _formats(r)
    assert 5 in r.rows("exact duplicate rows") and 11 in r.rows("outliers") and not r.clean
    assert {6, 7} <= set(r.rows("conflicting labels"))
    kinds = {f["kind"]: f["count"] for f in r.findings}
    # "c" is constant, and so is "m" once its missing values are set aside
    assert (
        kinds["constant columns"] == 2
        and kinds["mixed-type columns"] == 1
        and kinds["mostly missing columns"] == 1
    )
    assert es.data_issues({"a": [1.0, 2.0, 3.0]}).clean
    with pytest.raises(InputValidationError):
        es.data_issues(df, target="zz")
    with pytest.raises(InputValidationError):
        es.data_issues(df, text_threshold=2)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(0, 6), min_size=2, max_size=40), st.integers(0, 10**6))
def test_near_duplicate_text_matches_brute_force(codes, seed):
    from evalsuite.data_quality import _near_text_within, _shingles

    rng = np.random.default_rng(seed)
    base = [" ".join(rng.choice(list("abcdefgh"), 6)) for _ in range(7)]
    texts = np.array([base[c] + (" z" if rng.random() < 0.3 else "") for c in codes], dtype=object)
    count, rows, _ = _near_text_within(texts, 0.99, 2)
    sets = [_shingles(t, 2) for t in texts]
    brute = [
        (i, j)
        for i in range(len(sets))
        for j in range(i + 1, len(sets))
        if sets[i] and sets[j] and len(sets[i] & sets[j]) / len(sets[i] | sets[j]) >= 0.99
    ]
    assert count == len(brute) and rows == sorted({j for _, j in brute})


def test_label_issues_multilabel_and_regression():
    rng = np.random.default_rng(0)
    Y = (rng.random((500, 4)) < 0.3).astype(int)
    P = np.clip(0.5 * Y + 0.5 * rng.random((500, 4)), 0, 1)
    Yn = Y.copy()
    Yn[:20, 0] = 1 - Yn[:20, 0]
    r = es.label_issues_multilabel(Yn, P, labels=list("abcd"))
    _formats(r)
    cl = pytest.importorskip("cleanlab.multilabel_classification.filter")
    ref = np.flatnonzero(
        cl.find_label_issues([list(np.flatnonzero(x)) for x in Yn], P, filter_by="confident_learning")
    )
    assert sorted(r.indices.tolist()) == ref.tolist()
    for call in (
        lambda: es.label_issues_multilabel(Yn, P[:, :2]),
        lambda: es.label_issues_multilabel(Yn * 2, P),
        lambda: es.label_issues_multilabel(Yn, P * 2),
        lambda: es.label_issues_multilabel(Yn, P, labels=["a"]),
    ):
        with pytest.raises(InputValidationError):
            call()
    y = rng.normal(size=300)
    pr = y + rng.normal(0, 0.3, 300)
    y[[3, 50]] += 5
    rr = es.label_issues_regression(y, pr)
    assert set(rr.indices.tolist()) == {3, 50}
    assert es.label_issues_regression(np.ones(10), np.ones(10)).indices.size == 0
    for call in (
        lambda: es.label_issues_regression(y, pr[:5]),
        lambda: es.label_issues_regression([np.nan] * 3, [1] * 3),
        lambda: es.label_issues_regression(y, pr, threshold=0),
    ):
        with pytest.raises(InputValidationError):
            call()


def test_annotator_report():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 3, 300)
    acc = {"r1": 0.9, "r2": 0.9, "r3": 0.88, "r4": 0.5}
    df = pd.DataFrame(
        {a: np.where(rng.random(300) < q, truth, rng.integers(0, 3, 300)).astype(float) for a, q in acc.items()}
    )
    df.iloc[rng.random((300, 4)) < 0.1] = np.nan
    r = es.annotator_report(df)
    assert r.flagged == ["r4"]
    _formats(r)
    recs = [{"item": i, "annotator": a, "label": int(v)} for a in df for i, v in df[a].items() if v == v]
    assert es.annotator_report(recs).flagged == ["r4"]
    with pytest.raises(InputValidationError):
        es.annotator_report(df[["r1", "r2"]])
    with pytest.raises(InputValidationError):
        es.annotator_report([{"item": 1}])
    with pytest.raises(InputValidationError):
        es.annotator_report(pd.DataFrame({"a": [1, 1], "b": [1, 1], "c": [1, 1]}))
    sparse = es.annotator_report(pd.DataFrame({"a": [1, np.nan], "b": [0, 1], "c": [0, np.nan], "d": [1, 0]}))
    assert len(sparse.rows) == 4


# ------------------------------------------------------------------------------------------------ vision


def _pose(rng, k=17):
    g = np.column_stack([rng.uniform(100, 300, k), rng.uniform(100, 300, k), np.full(k, 2.0)])
    return g


def test_keypoints():
    rng = np.random.default_rng(0)
    gts, dts = [], []
    for _ in range(5):
        g = np.stack([_pose(rng), _pose(rng)])
        gts.append({"keypoints": g, "area": [5000.0, 9000.0]})
        dts.append({"keypoints": g[:, :, :2] + rng.normal(0, 1, (2, 17, 2)), "scores": [0.9, 0.8]})
    r = es.keypoint_ap(gts, dts)
    assert r["ap"] > 0.9
    _formats(r)
    oks = es.keypoint_oks(gts[0]["keypoints"], dts[0]["keypoints"], area=[5000.0, 9000.0])
    assert oks.shape == (2, 2) and oks[0, 0] > 0.9
    assert es.keypoint_oks([], dts[0]["keypoints"], area=[]).shape == (2, 0)
    flat = es.keypoint_oks(gts[0]["keypoints"].reshape(2, -1), dts[0]["keypoints"], area=[5000.0, 9000.0])
    assert np.allclose(flat, oks)
    hidden = gts[0]["keypoints"].copy()
    hidden[1, :, 2] = 0
    es.keypoint_ap([{"keypoints": hidden, "area": [5000.0, 9000.0], "boxes": [[0, 0, 10, 10]] * 2}], [dts[0]])
    es.keypoint_ap([{"keypoints": [], "area": []}], [{"keypoints": [], "scores": []}])
    bad = [
        lambda: es.keypoint_ap([], []),
        lambda: es.keypoint_ap(gts, dts, max_detections=0),
        lambda: es.keypoint_ap([1], [2]),
        lambda: es.keypoint_ap([{"keypoints": gts[0]["keypoints"], "area": [1.0]}], [dts[0]]),
        lambda: es.keypoint_ap([gts[0]], [{"keypoints": dts[0]["keypoints"], "scores": [1.0]}]),
        lambda: es.keypoint_ap([{**gts[0], "iscrowd": [0]}], [dts[0]]),
        lambda: es.keypoint_oks(gts[0]["keypoints"][:, :5], dts[0]["keypoints"], area=[1.0, 1.0]),
        lambda: es.keypoint_oks(gts[0]["keypoints"], dts[0]["keypoints"], area=[1.0]),
        lambda: es.keypoint_oks(gts[0]["keypoints"][:, :5], dts[0]["keypoints"][:, :5], area=[1.0, 1.0]),
        lambda: es.keypoint_oks(gts[0]["keypoints"], dts[0]["keypoints"], area=[1.0, 1.0], sigmas=[1.0]),
        lambda: es.keypoint_oks(gts[0]["keypoints"], dts[0]["keypoints"], area=[1.0, 1.0], boxes=[[1, 2]]),
        lambda: es.keypoint_oks(np.zeros((1, 17, 2)), dts[0]["keypoints"], area=[1.0]),
        lambda: es.keypoint_oks(gts[0]["keypoints"], np.full((2, 17, 2), np.nan), area=[1.0, 1.0]),
        lambda: es.keypoint_ap([gts[0], {"keypoints": np.zeros((1, 5, 3)), "area": [1.0]}], [dts[0], dts[0]]),
    ]
    for call in bad:
        with pytest.raises(InputValidationError):
            call()
    custom = es.keypoint_oks(
        np.tile([1.0, 1.0, 2.0], (1, 3, 1)), np.ones((1, 3, 2)), area=[10.0], sigmas=[0.1] * 3
    )
    assert custom[0, 0] == pytest.approx(1.0)


def test_panoptic_quality():
    seg = np.zeros((20, 20), dtype=np.int64)
    seg[:10, :10] = 1
    seg[10:, 10:] = 2
    seg[:10, 10:] = 3
    gt = {"segments": seg, "categories": {1: "car", 2: "car", 3: "sky"}, "iscrowd": {}}
    perfect = es.panoptic_quality(
        [gt], [{"segments": seg, "categories": {1: "car", 2: "car", 3: "sky"}}], things={"car"}
    )
    assert perfect.pq == 1.0 and perfect.things["pq"] == 1.0 and perfect.stuff["pq"] == 1.0
    _formats(perfect)
    pred = seg.copy()
    pred[seg == 2] = 0
    pred[:5, 15:] = 9  # a "car" over part of the sky: a false positive (one placed on void pixels would not be)
    r = es.panoptic_quality([gt], [{"segments": pred, "categories": {1: "car", 3: "sky", 9: "car"}}])
    assert r.per_class["car"]["fn"] == 1 and r.per_class["car"]["fp"] == 1 and r.per_class["sky"]["tp"] == 1
    on_void = seg.copy()
    on_void[seg == 2] = 0
    on_void[15:, :5] = 9
    v = es.panoptic_quality([gt], [{"segments": on_void, "categories": {1: "car", 3: "sky", 9: "car"}}])
    assert v.per_class["car"]["fp"] == 0
    crowd = {"segments": seg, "categories": {1: "car", 2: "car", 3: "sky", 7: "car"}, "iscrowd": {2: 1}}
    assert es.panoptic_quality([crowd], [{"segments": pred, "categories": {1: "car", 3: "sky", 9: "car"}}]).pq > 0
    for g, p in (
        ([gt], []),
        ([gt], [{"segments": seg}]),
        ([gt], [{"segments": seg[:5], "categories": {1: 1, 2: 1, 3: 1}}]),
        ([gt], [{"segments": seg.astype(float), "categories": {}}]),
        ([gt], [{"segments": seg, "categories": {1: "car"}}]),
    ):
        with pytest.raises(InputValidationError):
            es.panoptic_quality(g, p)


# ------------------------------------------------------------------------------------------------ ease of use


def test_explain():
    text = es.explain("mcc")
    assert "Matthews" in text and "Higher is better" in text
    assert "brier" in es.explain("classification.brier_score").lower()
    with pytest.raises(KeyError, match="Did you mean"):
        es.explain("f1_scor")
    with pytest.raises(KeyError, match="several"):
        es.explain("f")
    with pytest.raises(KeyError):
        es.explain("zzzzqqqq")


def test_interactive_report(tmp_path):
    pd = pytest.importorskip("pandas")
    y, p = _binary(300)
    df = pd.DataFrame({"label": y, "risk": p})
    page = es.auto_report(df).html
    assert "es-bar" in page and page.count("<script>") == 1
    assert "<script>" not in es.auto_report(df, interactive=False).html
    assert "<script>" in es.make_interactive("<p>x</p>")


def test_detect_models_and_cli(tmp_path, capsys, monkeypatch):
    pd = pytest.importorskip("pandas")
    from evalsuite.cli.main import main

    y, p = _binary(300)
    rng = np.random.default_rng(0)
    f = tmp_path / "d.csv"
    pd.DataFrame(
        {
            "label": y,
            "pred_lr": (p > 0.5).astype(int),
            "rf_pred": np.where(rng.random(300) < 0.8, y, 1 - y),
            "prob_lr": p,
        }
    ).to_csv(f, index=False)
    assert es.detect_models(["label", "pred_lr", "rf_pred", "prob_lr", "y_pred"]) == {
        "pred": {"lr": "pred_lr", "rf": "rf_pred"},
        "prob": {"lr": "prob_lr"},
    }
    assert main(["compare", str(f), "--resamples", "100"]) == 0
    assert main(["report", str(f), "--dry-run"]) == 0
    assert "detected" in capsys.readouterr().out
    g = tmp_path / "x.csv"
    pd.DataFrame({"a": [1, 2], "pred_m": [1, 2], "pred_n": [2, 2]}).to_csv(g, index=False)
    assert main(["compare", str(g)]) == 2


def test_assert_metric_and_plugin(tmp_path):
    y, p = _binary(400)
    r = es.evaluate(y, (p > 0.5).astype(int), y_prob=p, random_state=0)
    assert es.assert_metric(r, "roc_auc", ">=", 0.8, using="ci_low") >= 0.8
    es.assert_metric(r, "roc_auc", "<", 1.0)
    es.assert_metric(r, "roc_auc", "==", r.metrics["roc_auc"].value, tolerance=1e-12)
    es.assert_metric(r, "accuracy", "<=", 0.5, tolerance=1.0)
    for call in (
        lambda: es.assert_metric(r, "roc_auc", ">=", 0.99),
        lambda: es.assert_metric(r, "zz", ">", 0),
        lambda: es.assert_metric(r, "f1", ">", 0, using="ci_low"),
    ):
        with pytest.raises(es.MetricAssertionError):
            call()
    with pytest.raises(ValueError):
        es.assert_metric(r, "roc_auc", "~", 0.8)
    with pytest.raises(ValueError):
        es.assert_metric(r, "roc_auc", ">", 0.8, using="x")
    h = str(tmp_path / "h.jsonl")
    es.assert_no_regression(r, model="m", path=h)
    es.record_history(r, model="m", path=h)
    worse = es.evaluate(y, np.where(np.random.default_rng(1).random(400) < 0.5, y, 1 - y), random_state=0)
    with pytest.raises(es.MetricAssertionError, match="Regressed"):
        es.assert_no_regression(worse, model="m", path=h)
    from evalsuite import pytest_plugin

    assert pytest_plugin.assert_metric.__wrapped__() is es.assert_metric
    assert pytest_plugin.assert_no_regression.__wrapped__() is es.assert_no_regression


def test_history_cli_and_page(tmp_path, capsys):
    pd = pytest.importorskip("pandas")
    from evalsuite.cli.main import main

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    h = str(tmp_path / "h.jsonl")
    codes = []
    for i, q in enumerate((0.85, 0.9, 0.65)):
        f = tmp_path / f"r{i}.csv"
        pd.DataFrame({"y": y, "p": np.where(rng.random(400) < q, y, 1 - y)}).to_csv(f, index=False)
        codes.append(
            main(
                [
                    "evaluate",
                    str(f),
                    "--y-true",
                    "y",
                    "--y-pred",
                    "p",
                    "--metrics",
                    "accuracy",
                    "--check-history",
                    "m",
                    "--record",
                    "m",
                    "--history",
                    h,
                ]
            )
        )
    assert codes == [0, 0, 1]
    assert main(["history", "diff", "--file", h]) == 0
    assert "▼" in capsys.readouterr().out
    out = tmp_path / "hist.html"
    assert main(["history", "html", "--file", h, "-o", str(out)]) == 0
    assert "<svg" in out.read_text()
    assert main(["history", "diff", "--file", h, "--entries", "0", "9"]) == 2
    assert "No evaluations" in es.history_html([])


def test_serve_token():
    from http.server import BaseHTTPRequestHandler

    from evalsuite.workflow import _handler_class

    H = _handler_class(BaseHTTPRequestHandler, token="s3cret", timeout=5)  # noqa: S106 - test token

    def call(auth):
        h = H.__new__(H)
        raw = json.dumps({"y_true": [0, 1], "y_pred": [0, 1], "ci": False}).encode()
        h.path = "/evaluate"
        h.headers = {"Content-Length": str(len(raw)), **({"Authorization": auth} if auth else {})}
        h.rfile, h.wfile = io.BytesIO(raw), io.BytesIO()
        sent = {}
        h.send_response = lambda c: sent.setdefault("code", c)
        h.send_header = lambda *a: None
        h.end_headers = lambda: None
        h.do_POST()
        return sent["code"]

    assert call(None) == 401 and call("Bearer nope") == 401 and call("Bearer s3cret") == 200


# ------------------------------------------------------------------------------------------------ engine


@settings(max_examples=30, deadline=None)
@given(st.integers(2, 400), st.integers(1, 7), st.integers(0, 10**6))
def test_streaming_equals_batch(n, chunks, seed):
    from sklearn import metrics as skm

    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.round(rng.random(n), 2)
    pred = (p > 0.5).astype(int)
    acc = es.StreamingClassification()
    for part in np.array_split(np.arange(n), chunks):
        acc.update(y[part], pred[part], y_prob=p[part])
    r = acc.result()
    assert r["accuracy"] == pytest.approx(skm.accuracy_score(y, pred), abs=1e-12)
    assert r["brier_score"] == pytest.approx(skm.brier_score_loss(y, p), abs=1e-12)
    if 0 < y.sum() < n:
        assert r["roc_auc"] == pytest.approx(skm.roc_auc_score(y, p), abs=1e-12)
        assert r["average_precision"] == pytest.approx(skm.average_precision_score(y, p), abs=1e-12)


def test_streaming_regression_multiclass_and_errors():
    pd = pytest.importorskip("pandas")
    from sklearn import metrics as skm

    rng = np.random.default_rng(0)
    y = rng.normal(size=5000)
    q = y + rng.normal(0, 0.5, 5000)
    a = es.StreamingRegression().update(y[:2000], q[:2000])
    b = es.StreamingRegression().update(y[2000:], q[2000:])
    r = a.merge(b).result()
    assert r["mae"] == pytest.approx(skm.mean_absolute_error(y, q)) and r["r2"] == pytest.approx(
        skm.r2_score(y, q)
    )
    _formats(r)
    df = pd.DataFrame({"y": y, "q": q})
    assert es.stream_evaluate([df[:100], df[100:]], y_true="y", y_pred="q")["mse"] == pytest.approx(
        skm.mean_squared_error(y[:], q[:])
    )
    ym = rng.integers(0, 4, 3000)
    pm = np.where(rng.random(3000) < 0.7, ym, rng.integers(0, 4, 3000))
    m = es.StreamingClassification().update(ym, pm).result()
    assert m["mcc"] == pytest.approx(skm.matthews_corrcoef(ym, pm)) and m["balanced_accuracy"] == pytest.approx(
        skm.balanced_accuracy_score(ym, pm)
    )
    s = es.StreamingClassification(pos_label=1, score_decimals=2).update([0, 1, 1], y_prob=[0.1, 0.8, 0.6])
    assert s.result()["roc_auc"] == 1.0
    s2 = es.StreamingClassification().update([0, 1], [0, 1])
    s2.merge(es.StreamingClassification().update([1, 0], [1, 1], y_prob=[0.9, 0.2]))
    assert s2.n == 4
    bad = [
        lambda: es.StreamingClassification().update([0, 1]),
        lambda: es.StreamingClassification().update([0, 1], [0]),
        lambda: es.StreamingClassification().update([0, 1], y_prob=[0.1]),
        lambda: es.StreamingClassification().update([0, 1], y_prob=[0.1, 2]),
        lambda: es.StreamingClassification().update([0, 1, 2], y_prob=[0.1, 0.2, 0.3]),
        lambda: es.StreamingClassification().result(),
        lambda: es.StreamingClassification().update([0, 1], [0, 1]).result(level=2),
        lambda: es.StreamingRegression().update([1.0], [1.0, 2.0]),
        lambda: es.StreamingRegression().update([np.nan], [1.0]),
        lambda: es.StreamingRegression().update([1.0], [1.0]).result(),
        lambda: es.stream_evaluate([], y_true="y"),
        lambda: es.stream_evaluate([[1, 2]], y_true="y"),
        lambda: es.stream_evaluate([df], y_true="y", task="nope"),
        lambda: es.stream_evaluate([df], y_true="y", task="regression"),
    ]
    for call in bad:
        with pytest.raises(InputValidationError):
            call()


def test_multilabel_ranking_functions():
    from sklearn import metrics as skm

    rng = np.random.default_rng(0)
    Y = (rng.random((300, 5)) < 0.3).astype(int)
    S = np.round(rng.random((300, 5)), 2)
    w = rng.random(300)
    for f, g in (
        (es.label_ranking_average_precision, skm.label_ranking_average_precision_score),
        (es.coverage_error, skm.coverage_error),
        (es.ranking_loss, skm.label_ranking_loss),
    ):
        assert f(Y, S, sample_weight=w) == pytest.approx(g(Y, S, sample_weight=w), abs=1e-12)
    for call in (
        lambda: es.coverage_error(Y, S[:, :2]),
        lambda: es.coverage_error(Y[:0], S[:0]),
        lambda: es.coverage_error(Y, S, sample_weight=[1.0]),
    ):
        with pytest.raises(InputValidationError):
            call()


def test_native_kernels_match_python(monkeypatch):
    import evalsuite._native as native
    from evalsuite import data_quality as dq
    from evalsuite.recalibration import _pava

    if native.core is None:
        pytest.skip("compiled core not available")
    rng = np.random.default_rng(0)
    sets = [dq._shingles(" ".join(rng.choice(list("abcdefgh"), int(rng.integers(0, 12)))), 2) for _ in range(50)]
    x = np.round(rng.random(500), 2)
    yv = (rng.random(500) < x).astype(float)
    a, b = dq._minhash(sets, 16, 0), _pava(x, yv, np.ones(500))
    monkeypatch.setattr(native, "core", None)
    assert np.array_equal(a, dq._minhash(sets, 16, 0))
    c = _pava(x, yv, np.ones(500))
    assert np.array_equal(b[0], c[0]) and np.array_equal(b[1], c[1])


def test_fuzz_found_bugs_stay_fixed():
    # integer outcomes with float predictions are the same labels (once crashed with a KeyError)
    r = es.StreamingClassification().update(np.array([0, 1, 1]), np.array([0.0, 1.0, 0.0])).result()
    assert r["accuracy"] == pytest.approx(2 / 3)
    # huge values give inf, not OverflowError
    big = es.StreamingRegression().update([1e300, -1e300, 0.0], [0.0, 0.0, 1e300]).result()
    assert big.n == 3
    # empty multi-label input is a clear error
    for call in (
        lambda: es.label_issues_multilabel(np.zeros((0, 2)), np.zeros((0, 2))),
        lambda: es.conformal_multilabel(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((1, 2))),
    ):
        with pytest.raises(InputValidationError):
            call()
    # text labels with probabilities, and text scores
    assert es.per_example_loss(np.array(["no", "yes", "yes"]), y_prob=[0.2, 0.9, 0.4]).shape == (3,)
    with pytest.raises(InputValidationError):
        es.per_example_loss(np.array(["a", "a"]), y_prob=[0.2, 0.9])
    with pytest.raises(InputValidationError):
        es.coverage_error([[0, 1]], [["a", "b"]])


def test_auto_report_text_in_probability_column():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"label": [0, 1, 0, 1] * 5, "prob": ["0.5", "x", "0.1", "0.2"] * 5})
    with pytest.raises(InputValidationError, match="not a number"):
        es.auto_report(df)
