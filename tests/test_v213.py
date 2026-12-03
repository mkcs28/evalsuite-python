"""2.1.3: LLM evaluation without third-party libraries — the Porter stemmer, plain-HTTP model providers, the
benchmark loader and Parquet reader, and the bundled WordNet synonym table — each checked against the library or
service behaviour it replaces."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import numpy as np
import pytest

import evalsuite as es
from evalsuite import llm_eval
from evalsuite.core.exceptions import InputValidationError
from evalsuite.text._porter import porter_stem

# ------------------------------------------------------------------------------------------------- stemmer


def test_porter_matches_nltk():
    nltk_porter = pytest.importorskip("nltk.stem.porter")
    ref = nltk_porter.PorterStemmer()
    rng = np.random.default_rng(0)
    suffixes = [
        "", "s", "es", "ies", "ied", "ing", "ed", "eed", "ly", "ally", "ational", "tional", "enci", "anci", "izer",
        "bli", "alli", "entli", "eli", "ousli", "ization", "ation", "ator", "alism", "iveness", "fulness",
        "ousness", "aliti", "iviti", "biliti", "fulli", "logi", "icate", "ative", "alize", "iciti", "ical", "ful",
        "ness", "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "sion", "tion",
        "ou", "ism", "ate", "iti", "ous", "ive", "ize", "e", "ll", "y", "yy", "ying", "ss", "sses", "at", "bl", "iz",
    ]  # fmt: skip
    letters = list("bcdfghjklmnprstvwxyzaeiouy")
    words = {
        "".join(rng.choice(letters, int(rng.integers(1, 8)))) + str(rng.choice(suffixes)) for _ in range(30000)
    }
    words |= {"skies", "dying", "news", "innings", "proceed", "generously", "relational", "conditional", "rational",
              "valenci", "hesitanci", "digitizer", "conformabli", "radicalli", "differentli", "vileli", "analogousli",
              "vietnamization", "predication", "operator", "feudalism", "decisiveness", "hopefulness", "callousness",
              "formaliti", "sensitiviti", "sensibiliti", "triplicate", "formative", "formalize", "electriciti",
              "electrical", "hopeful", "goodness", "revival", "allowance", "inference", "airliner", "gyroscopic",
              "adjustable", "defensible", "irritant", "replacement", "adjustment", "dependent", "adoption", "homologou",
              "communism", "activate", "angulariti", "homologous", "effective", "bowdlerize", "probate", "rate",
              "cease", "controll", "roll", "Running", "FLIES", "a", "is", "yy", "by"}  # fmt: skip
    bad = [(w, porter_stem(w), ref.stem(w)) for w in words if porter_stem(w) != ref.stem(w)]
    assert not bad, bad[:10]


def test_meteor_needs_no_nltk(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "nltk", None)
    monkeypatch.setitem(sys.modules, "nltk.stem", None)
    monkeypatch.setitem(sys.modules, "nltk.stem.porter", None)
    from evalsuite.text import generation

    generation._porter_stem.cache_clear()
    r = es.meteor(["the cats are running quickly"], ["a cat runs quick"])
    assert 0 < float(r.value) < 1


def test_moverscore_equals_pot():
    ot = pytest.importorskip("ot")
    from evalsuite.text.semantic import _emd

    rng = np.random.default_rng(1)
    for _ in range(50):
        n, m = int(rng.integers(1, 25)), int(rng.integers(1, 25))
        a, b = rng.random(n), rng.random(m)
        a, b = a / a.sum(), b / b.sum()
        c = rng.random((n, m))
        assert _emd(a, b, c) == pytest.approx(float(ot.emd2(a, b, c)), rel=1e-12, abs=1e-14)


# ---------------------------------------------------------------------------------------------- providers


class _Provider(BaseHTTPRequestHandler):
    """Imitates the three APIs: records each request, answers with each API's response shape."""

    seen: ClassVar[list[dict[str, Any]]] = []
    fail: ClassVar[dict[str, tuple[int, dict[str, str], int]]] = {}  # model -> (status, headers, times left)

    def log_message(self, *a: Any) -> None:  # quiet
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(
            {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
        )
        model = body.get("model") or self.path.split("/models/")[-1].split(":")[0]
        if model in self.fail and self.fail[model][2] > 0:
            status, headers, left = self.fail[model]
            self.fail[model] = (status, headers, left - 1)
            payload = json.dumps({"error": {"message": f"failed with {status}"}}).encode()
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path.endswith("/chat/completions"):
            out = {
                "choices": [{"message": {"content": "openai-ok"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1},
            }
        elif self.path.endswith("/v1/messages"):
            out = {"content": [{"type": "text", "text": "claude-"}, {"type": "text", "text": "ok"}],
                   "usage": {"input_tokens": 5, "output_tokens": 2}}  # fmt: skip
        else:
            out = {"candidates": [{"content": {"parts": [{"text": "gemini-ok"}]}}],
                   "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4}}  # fmt: skip
        payload = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def provider(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("OPENAI_BASE_URL", url + "/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("GEMINI_BASE_URL", url + "/v1beta")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gk-test")
    monkeypatch.setattr("evalsuite.llm_eval.time.sleep", lambda s: None)
    _Provider.seen.clear()
    _Provider.fail.clear()
    yield url
    server.shutdown()


def test_openai_anthropic_gemini_over_http(provider):
    o = es.run_model(["p"], "openai:gpt-x", system="s", temperature=0, cache=False)[0]
    assert (o["prediction"], o["input_tokens"], o["output_tokens"]) == ("openai-ok", 4, 1)
    req = _Provider.seen[-1]
    assert req["path"] == "/v1/chat/completions" and req["headers"]["authorization"] == "Bearer sk-test"
    assert req["body"] == {"model": "gpt-x", "temperature": 0,
                           "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "p"}]}  # fmt: skip

    a = es.run_model(["p"], "anthropic:claude-x", system="s", max_tokens=10, cache=False)[0]
    assert (a["prediction"], a["input_tokens"], a["output_tokens"]) == ("claude-ok", 5, 2)
    req = _Provider.seen[-1]
    assert req["path"] == "/v1/messages"
    assert req["headers"]["x-api-key"] == "ak-test" and req["headers"]["anthropic-version"] == "2023-06-01"
    assert req["body"] == {"model": "claude-x", "max_tokens": 10, "system": "s",
                           "messages": [{"role": "user", "content": "p"}]}  # fmt: skip
    es.run_model(["q"], "anthropic:claude-x", cache=False)
    assert _Provider.seen[-1]["body"]["max_tokens"] == 1024 and "system" not in _Provider.seen[-1]["body"]

    g = es.run_model(["p"], "gemini:flash", system="s", max_tokens=5, top_p=0.9, cache=False)[0]
    assert (g["prediction"], g["input_tokens"], g["output_tokens"]) == ("gemini-ok", 3, 4)
    req = _Provider.seen[-1]
    assert req["path"] == "/v1beta/models/flash:generateContent" and req["headers"]["x-goog-api-key"] == "gk-test"
    assert req["body"] == {"contents": [{"role": "user", "parts": [{"text": "p"}]}],
                           "generationConfig": {"maxOutputTokens": 5, "topP": 0.9},
                           "systemInstruction": {"parts": [{"text": "s"}]}}  # fmt: skip


def test_compatible_servers_and_keys(provider, monkeypatch):
    es.run_model(["x"], "compatible:m", base_url=provider + "/v1", cache=False)
    assert "authorization" in _Provider.seen[-1]["headers"]  # OPENAI_API_KEY is sent when set
    monkeypatch.delenv("OPENAI_API_KEY")
    es.run_model(["x"], "compatible:m", base_url=provider + "/v1", cache=False)
    assert "authorization" not in _Provider.seen[-1]["headers"]  # local servers need no key
    with pytest.raises(InputValidationError, match="OPENAI_API_KEY"):
        es.run_model(["x"], "openai:gpt", cache=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(InputValidationError, match="ANTHROPIC_API_KEY"):
        es.run_model(["x"], "anthropic:c", cache=False)
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "g2")
    es.run_model(["x"], "gemini:flash", cache=False)
    assert _Provider.seen[-1]["headers"]["x-goog-api-key"] == "g2"
    monkeypatch.delenv("GOOGLE_API_KEY")
    with pytest.raises(InputValidationError, match="GEMINI_API_KEY"):
        es.run_model(["x"], "gemini:flash", cache=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(InputValidationError, match="MISTRAL_API_KEY"):
        es.run_model(["x"], "mistral:small", cache=False)


def test_http_errors_follow_the_retry_policy(provider):
    _Provider.fail["busy"] = (429, {"Retry-After": "1"}, 2)  # rate-limited twice, then fine
    out = es.run_model(["p"], "openai:busy", cache=False, retries=3)[0]
    assert out["prediction"] == "openai-ok"
    assert sum(1 for r in _Provider.seen if r["body"].get("model") == "busy") == 3
    _Provider.fail["badkey"] = (401, {}, 99)  # permanent: no retries
    rec = es.run_model(["p"], "openai:badkey", cache=False, retries=3)[0]
    assert sum(1 for r in _Provider.seen if r["body"].get("model") == "badkey") == 1
    assert "401" in str(rec.get("error", "")) and "sk-test" not in json.dumps(rec)  # the key never leaks
    from evalsuite._http import HTTPStatusError

    e = HTTPStatusError(503, "x", {"Retry-After": "7"})
    assert llm_eval._status(e) == 503 and llm_eval._retry_after(e) == 7.0 and not llm_eval._permanent(e)


def test_only_http_urls(provider):
    from evalsuite._http import get_bytes, post_json

    with pytest.raises(InputValidationError, match="http"):
        post_json("file:///etc/passwd", {}, {})
    with pytest.raises(InputValidationError, match="http"):
        get_bytes("ftp://example.com/x")


# ------------------------------------------------------------------------------------ parquet and benchmarks


def _table():
    pa = pytest.importorskip("pyarrow")
    n = 120
    return pa.table(
        {
            "i": pa.array([1, None, 3, -4] * (n // 4), pa.int64()),
            "i32": pa.array([7, -8, None, 9] * (n // 4), pa.int32()),
            "f": [0.5, 1.5, None, -2.0] * (n // 4),
            "s": ["a", "bé", None, "long text " * 3] * (n // 4),
            "b": [True, False, None, True] * (n // 4),
            "l": [[1, 2], [], None, [3, None]] * (n // 4),
            "ls": [["x"], ["y", "z"], [], None] * (n // 4),
            "st": [
                {"label": ["A", "B"], "text": ["t1", "t2"]},
                None,
                {"label": [], "text": []},
                {"label": ["C"], "text": [None]},
            ]
            * (n // 4),
            "m": pa.array(
                [[("k", 1)], [], None, [("a", 2), ("b", 3)]] * (n // 4), pa.map_(pa.string(), pa.int64())
            ),
            "ll": [[[1], [2, 3]], [[]], None, [None, [4]]] * (n // 4),
            "fx": pa.array([b"abcd", None, b"wxyz", b"0000"] * (n // 4), pa.binary(4)),
        }
    )


def _expected(t):
    return [dict(r, m=None if r["m"] is None else dict(r["m"])) for r in t.to_pylist()]


@pytest.mark.parametrize("compression", ["none", "snappy", "gzip"])
@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("mode", ["dict", "plain", "delta"])
def test_parquet_reader_matches_pyarrow(compression, version, mode):
    import io

    pq = pytest.importorskip("pyarrow.parquet")

    from evalsuite._parquet import read_parquet

    t = _table()
    kw: dict[str, Any] = {"compression": compression, "data_page_version": version, "row_group_size": 50,
                          "data_page_size": 200, "use_dictionary": mode == "dict"}  # fmt: skip
    if mode == "delta":
        kw["column_encoding"] = {"i": "DELTA_BINARY_PACKED", "i32": "DELTA_BINARY_PACKED", "s": "DELTA_BYTE_ARRAY",
                                 "f": "BYTE_STREAM_SPLIT", "fx": "BYTE_STREAM_SPLIT"}  # fmt: skip
    buf = io.BytesIO()
    pq.write_table(t, buf, **kw)
    assert read_parquet(buf.getvalue()) == _expected(t)
    assert read_parquet(buf.getvalue(), columns=["s", "nope"]) == [{"s": r["s"]} for r in t.to_pylist()]


def test_parquet_more_encodings_and_errors():
    import io

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    from evalsuite._parquet import ParquetError, _decompress, read_parquet, snappy_decompress

    t = pa.table({"s": ["x" * (i % 7) for i in range(300)], "b": [i % 3 == 0 for i in range(300)]})
    buf = io.BytesIO()
    pq.write_table(t, buf, use_dictionary=False, column_encoding={"s": "DELTA_LENGTH_BYTE_ARRAY", "b": "RLE"},
                   data_page_version="2.0")  # fmt: skip
    assert read_parquet(buf.getvalue()) == t.to_pylist()
    with pytest.raises(ParquetError, match="PAR1"):
        read_parquet(b"not parquet at all")
    with pytest.raises(ParquetError, match="LZ4"):
        _decompress(5, b"", 0)
    assert snappy_decompress(b"\x05\x10hello") == b"hello"
    with pytest.raises(ParquetError):
        snappy_decompress(b"\x09\x10hello\x0d\x09")  # copy from before the start
    try:
        from compression import zstd  # type: ignore[import-not-found, unused-ignore]  # noqa: F401
    except ImportError:
        with pytest.raises(ParquetError, match=r"3\.14"):
            _decompress(6, b"", 0)


class _Hub(BaseHTTPRequestHandler):
    files: ClassVar[dict[str, bytes]] = {}
    hits: ClassVar[list[tuple[str, str]]] = []

    def log_message(self, *a: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.hits.append((self.path, self.headers.get("Authorization", "")))
        host = f"http://127.0.0.1:{self.server.server_port}"
        if self.path.startswith("/api/datasets/"):
            key = self.path[len("/api/datasets/") :]
            names = sorted(k for k in self.files if k.startswith(key.replace("/parquet/", "/") + "/"))
            body = json.dumps([f"{host}/files/{n}" for n in names]).encode() if names else b'{"error": "nope"}'
            status = 200 if names else 404
        else:
            body = self.files.get(self.path[len("/files/") :], b"")
            status = 200 if body else 404
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_load_benchmark_downloads_and_reads_parquet(monkeypatch, tmp_path):
    import io

    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def pqbytes(rows):
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(rows), buf)
        return buf.getvalue()

    gsm = [{"question": f"{i}+1?", "answer": f"work #### {i + 1}"} for i in range(5)]
    arc = [{"id": "q", "question": "Q", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "B"}]
    _Hub.files = {
        "openai/gsm8k/main/test/0": pqbytes(gsm[:3]),
        "openai/gsm8k/main/test/1": pqbytes(gsm[3:]),
        "allenai/ai2_arc/ARC-Challenge/test/0": pqbytes(arc),
    }
    _Hub.hits.clear()
    server = HTTPServer(("127.0.0.1", 0), _Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    try:
        items = es.load_benchmark("gsm8k", cache_dir=str(tmp_path))
        assert [x["reference"] for x in items] == ["1", "2", "3", "4", "5"] and items[4]["id"] is not None
        assert all(auth == "Bearer hf-secret" for _, auth in _Hub.hits)
        n = len(_Hub.hits)
        assert len(es.load_benchmark("gsm8k", cache_dir=str(tmp_path), limit=2)) == 2
        assert len(_Hub.hits) == n  # served from the cache
        assert es.load_benchmark("arc", cache_dir=str(tmp_path))[0]["reference"] == "B"
        with pytest.raises(InputValidationError, match="HF_TOKEN"):
            es.load_benchmark("mmlu", cache_dir=str(tmp_path))
    finally:
        server.shutdown()


# ------------------------------------------------------------------------------------------------- wordnet


def test_bundled_wordnet_matches_nltk():
    wordnet = pytest.importorskip("nltk.corpus").wordnet
    try:
        wordnet.ensure_loaded()
    except LookupError:
        pytest.skip("NLTK's WordNet data is not downloaded")
    from evalsuite.text._wordnet import synset_names

    words = list(wordnet._lemma_pos_offset_map)[::7]
    words += [w + s for w in words[::5] for s in ("s", "es", "ed", "ing", "er", "est", "ies", "men")]
    words += ["Dogs", "geese", "ran", "better", "x", ""]
    bad = [w for w in words if synset_names(w) != {s.name() for s in wordnet.synsets(w)}]
    assert not bad, bad[:10]


def test_spice_wordnet_needs_no_nltk(monkeypatch):
    import sys

    from evalsuite.text._wordnet import synset_names

    monkeypatch.setitem(sys.modules, "nltk", None)
    monkeypatch.setitem(sys.modules, "nltk.corpus", None)
    assert {"dog.n.01", "chase.v.01"} <= synset_names("dogs")
    assert "goose.n.01" in synset_names("Geese") and "run.v.01" in synset_names("ran")
    assert synset_names("qwxzv") == frozenset()
    parse = {"a dog runs": [("dog",), ("run",), ("dog", "run")], "a hound running": [("hound",), ("run",),
             ("hound", "run")]}  # fmt: skip
    plain = es.spice(["a dog runs"], ["a hound running"], parser=parse.__getitem__)
    syn = es.spice(["a dog runs"], ["a hound running"], parser=parse.__getitem__, synonyms="wordnet")
    assert float(syn.value) > float(plain.value)


# ------------------------------------------------------------------------------- compiled CRPS / Clopper–Pearson


def test_clopper_pearson_core_matches_python(monkeypatch):
    from evalsuite import _special
    from evalsuite._native import core
    from evalsuite.stats import intervals

    if core is None:
        pytest.skip("compiled core not built")
    rng = np.random.default_rng(5)
    for _ in range(3000):
        n = int(rng.choice([1, 3, 10, 100, 1000, 10**5, 10**7]) * rng.random()) + 1
        k = int(rng.integers(0, n + 1))
        level = float(rng.choice([0.9, 0.95, 0.99, rng.random() * 0.98 + 0.01]))
        fast = es.proportion_ci(k, n, level=level, method="clopper-pearson")
        monkeypatch.setattr(intervals, "core", None)
        slow = es.proportion_ci(k, n, level=level, method="clopper-pearson")
        monkeypatch.setattr(intervals, "core", core)
        assert (fast.low, fast.high) == (slow.low, slow.high), (k, n, level)
    for _ in range(3000):
        a, b = (float(rng.choice([0.01, 0.5, 3, 300, 1e5]) * rng.random() + 1e-4) for _ in range(2))
        p = float(rng.random())
        x, y = _special.betaincinv(a, b, p), core.betaincinv(a, b, p)
        assert x == y or (np.isnan(x) and np.isnan(y)), (a, b, p)
    with pytest.raises(ValueError):
        core.clopper_pearson(3, 2, 0.05)


def test_betaincinv_tiny_shape_no_longer_raises():
    from evalsuite import _special

    stats = pytest.importorskip("scipy.special")
    for a, b, p in [(0.0023650039568236356, 2.332732371645116, 0.17007850161486648), (1e-4, 0.5, 0.3)]:
        got = _special.betaincinv(a, b, p)  # used to raise (log of an underflowed x, exp overflow)
        assert got == pytest.approx(float(stats.betaincinv(a, b, p)), rel=1e-6, abs=1e-300)


def test_crps_core_matches_numpy(monkeypatch):
    import evalsuite._native as native

    if native.core is None:
        pytest.skip("compiled core not built")
    rng = np.random.default_rng(6)
    for t in range(400):
        n = int(rng.choice([1, 7, 50, 3000]))
        m = int(rng.choice([1, 2, 5, 8, 9, 16, 17, 32, 33, 130]))
        y = rng.normal(size=n) * 10
        e = y[:, None] + rng.normal(size=(n, m)) * rng.random() * 5
        if t % 4 == 0:
            e = np.round(e, 1)
            e[:, ::3] = -0.0
        fast = es.crps(y, ensemble=e).value
        monkeypatch.setattr(native, "core", None)
        slow = es.crps(y, ensemble=e).value
        monkeypatch.undo()
        assert fast == slow, (n, m)
    for bad in ([[np.nan, 1.0]], [[np.inf, 1.0]]):
        with pytest.raises(InputValidationError, match="finite"):
            es.crps([1.0], ensemble=bad)
    ps = pytest.importorskip("properscoring")
    y = rng.normal(size=200)
    e = y[:, None] + rng.normal(size=(200, 20))
    assert es.crps(y, ensemble=e).value == pytest.approx(float(ps.crps_ensemble(y, e).mean()), rel=1e-12)


def test_conda_recipe_script(tmp_path):
    import hashlib
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "conda_recipe.py"
    if not script.exists() or not (root / "conda" / "recipe.yaml").exists():
        pytest.skip("not a source checkout")
    spec = importlib.util.spec_from_file_location("conda_recipe", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sdist = tmp_path / "evalsuite_python-9.8.7.tar.gz"
    sdist.write_bytes(b"pretend sdist")
    out = tmp_path / "recipe.yaml"
    assert mod.main(["--sdist", str(sdist), "--out", str(out)]) == 0
    text = out.read_text()
    assert 'version: "9.8.7"' in text and f"sha256: {hashlib.sha256(b'pretend sdist').hexdigest()}" in text
