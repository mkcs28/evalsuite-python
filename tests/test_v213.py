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
