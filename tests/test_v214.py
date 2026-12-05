"""2.1.4: more model providers over plain HTTP, the one-call benchmark runner, judge scoring, speed paths."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, ClassVar

import pytest

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError


class _API(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []
    answer: ClassVar[str] = "ok"

    def log_message(self, *a: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(
            {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
        )
        if self.path.endswith("/v2/chat"):
            out: dict[str, Any] = {
                "message": {"content": [{"type": "text", "text": self.answer}]},
                "usage": {"tokens": {"input_tokens": 7, "output_tokens": 2}},
            }
        else:
            out = {
                "choices": [{"message": {"content": self.answer}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }
        payload = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def api(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _API)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _API.seen.clear()
    _API.answer = "ok"
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_azure_and_cohere(api, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", api + "/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
    out = es.run_model(["p"], "azure:my deploy", system="s", cache=False)[0]
    assert (out["prediction"], out["input_tokens"]) == ("ok", 3)
    req = _API.seen[-1]
    assert req["path"] == "/openai/deployments/my%20deploy/chat/completions?api-version=2024-10-21"
    assert req["headers"]["api-key"] == "az-key" and "authorization" not in req["headers"]
    assert "model" not in req["body"] and req["body"]["messages"][0] == {"role": "system", "content": "s"}
    monkeypatch.setenv("COHERE_BASE_URL", api)
    monkeypatch.setenv("COHERE_API_KEY", "co-key")
    c = es.run_model(["p"], "cohere:command-r", cache=False)[0]
    assert (c["prediction"], c["input_tokens"], c["output_tokens"]) == ("ok", 7, 2)
    assert _API.seen[-1]["path"] == "/v2/chat" and _API.seen[-1]["headers"]["authorization"] == "Bearer co-key"
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT")
    with pytest.raises(InputValidationError, match="AZURE_OPENAI_ENDPOINT"):
        es.run_model(["p"], "azure:x", cache=False)
    monkeypatch.delenv("COHERE_API_KEY")
    with pytest.raises(InputValidationError, match="COHERE_API_KEY"):
        es.run_model(["p"], "cohere:x", cache=False)


@pytest.mark.parametrize(
    "provider,env",
    [
        ("groq", "GROQ_API_KEY"),
        ("together", "TOGETHER_API_KEY"),
        ("deepseek", "DEEPSEEK_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("fireworks", "FIREWORKS_API_KEY"),
        ("xai", "XAI_API_KEY"),
        ("perplexity", "PERPLEXITY_API_KEY"),
    ],
)
def test_openai_compatible_hosts(api, monkeypatch, provider, env):
    monkeypatch.setenv(env, "k-" + provider)
    out = es.run_model(["p"], f"{provider}:m", base_url=api + "/v1", cache=False)[0]
    assert out["prediction"] == "ok"
    assert _API.seen[-1]["path"] == "/v1/chat/completions"
    assert _API.seen[-1]["headers"]["authorization"] == "Bearer k-" + provider
    monkeypatch.delenv(env)
    with pytest.raises(InputValidationError, match=env):
        es.run_model(["p"], f"{provider}:m", cache=False)


def test_local_servers_need_no_key(api, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for provider in ("lmstudio", "llamacpp", "ollama", "vllm"):
        assert es.run_model(["p"], f"{provider}:m", base_url=api + "/v1", cache=False)[0]["prediction"] == "ok"
        assert "authorization" not in _API.seen[-1]["headers"]


# ------------------------------------------------------------------------------------------- benchmarks


_ROWS = {
    "hellaswag": {"ind": 7, "activity_label": "Cooking", "ctx": "She cracks an egg", "endings": ["a", "b", "c", "d"],
                  "label": "2"},
    "winogrande": {"sentence": "The cup broke the _ .", "option1": "x", "option2": "y", "answer": "2"},
    "piqa": {"goal": "open a jar", "sol1": "twist", "sol2": "hit", "label": 0},
    "boolq": {"question": "is water wet", "passage": "Water.", "answer": False},
    "commonsenseqa": {"id": "q1", "question": "Q?", "choices": {"label": ["A", "B", "C", "D", "E"],
                      "text": ["1", "2", "3", "4", "5"]}, "answerKey": "D"},
    "openbookqa": {"id": "o1", "question_stem": "Q?", "choices": {"label": ["A", "B", "C", "D"],
                   "text": ["1", "2", "3", "4"]}, "answerKey": "B"},
    "sciq": {"question": "What?", "distractor1": "d1", "distractor2": "d2", "distractor3": "d3",
             "correct_answer": "right", "support": ""},
    "mmlu-pro": {"question_id": 5, "question": "Q?", "options": list("0123456789"), "answer": "H", "answer_index": 7,
                 "category": "law"},
    "gpqa": {"Record ID": "r1", "Question": " Q? ", "Correct Answer": "c", "Incorrect Answer 1": "i1",
             "Incorrect Answer 2": "i2", "Incorrect Answer 3": "i3", "High-level domain": "Physics"},
    "math500": {"unique_id": "m1", "problem": "1/2?", "answer": "\\frac{1}{2}", "subject": "Algebra"},
    "mbpp": {"task_id": 11, "text": "Add.", "code": "def f(): pass", "test_list": ["assert f() is None"]},
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_ROWS))
def test_new_benchmark_converters(name):
    s = es.BENCHMARKS[name]
    item = s.convert(0, _ROWS[name])
    assert item["prompt"] and item["reference"] is not None
    if s.multiple_choice:
        gold = item["choices"]["ABCDEFGHIJ".index(item["reference"])]
        expected = {"hellaswag": "c", "winogrande": "y", "piqa": "twist", "boolq": "no", "commonsenseqa": "4",
                    "openbookqa": "2", "sciq": "right", "mmlu-pro": "7", "gpqa": "c"}[name]  # fmt: skip
        assert gold == expected
        assert item == s.convert(0, _ROWS[name])  # shuffled options are the same every time


def test_math_and_yes_no_scorers():
    from evalsuite.harness import _scorer
    from evalsuite.text.reasoning import extract_answer, normalize_math_answer

    m = _scorer("math")
    assert m("so \\boxed{\\dfrac12}", "\\frac{1}{2}") == (1.0, True)
    assert m("so \\boxed{0.5}", "\\boxed{\\frac{1}{2}}") == (1.0, True)
    assert m("\\boxed{3}", "4") == (0.0, True) and m("no box", "4") == (0.0, False)
    for a, b in [("x = 5", "5"), ("5^\\circ", "5"), ("\\left(1,2\\right)", "(1,2)"), ("\\sqrt2", "\\sqrt{2}"),
                 ("10\\%", "10"), (".5", "1/2"), ("12 \\text{ cm}", "12"), ("\\$5", "5")]:  # fmt: skip
        assert normalize_math_answer(a) == normalize_math_answer(b), (a, b)
    assert extract_answer("\\boxed{7}", style="math") == "7"
    y = _scorer("yes_no")
    assert y("I think yes.", "yes") == (1.0, True) and y("False", "true") == (0.0, True)
    assert y("unsure", "yes") == (0.0, False)


# -------------------------------------------------------------------------------------- runners


def _items(n=12):
    return [{"id": i, "prompt": f"What is {i}+1?", "reference": str(i + 1), "category": "even" if i % 2 else "odd"}
            for i in range(n)]  # fmt: skip


def test_run_benchmark_with_callables():
    def good(p):
        return f"#### {int(p.split()[2].split('+')[0]) + 1}"

    def bad(p):
        return "#### 0"

    board = es.run_benchmark("gsm8k", {"good": good, "bad": bad}, items=_items(), cache=False)
    by = {r["model"]: r for r in board.rows}
    assert by["good"]["score"] == 1.0 and by["bad"]["score"] == 0.0
    assert set(board.runs) == {"good", "bad"} and board.runs["good"][0]["prediction"] == "#### 1"
    with pytest.raises(InputValidationError, match="never"):
        es.run_benchmark("humaneval", good, items=_items())
    with pytest.raises(InputValidationError, match="at least one"):
        es.run_benchmark("gsm8k", {}, items=_items())


def test_run_judge_and_rubric():
    from evalsuite.llm_runner import parse_score, parse_verdict

    def judge(text):  # prefers the response containing "good", whichever side it is on
        a = text.split("[Response A]")[1].split("[Response B]")[0]
        return "Reasoning.\nVerdict: A" if "good" in a else "Verdict: B"

    prompts = [f"q{i}" for i in range(15)]
    resp = {"m1": ["good answer"] * 15, "m2": ["meh"] * 15, "m3": ["meh too"] * 15}
    rep, recs = es.run_judge(prompts, resp, judge=judge, cache=False, return_records=True)
    assert len(recs) == 15 * 3 and all("verdict_swapped" in r for r in recs)
    top = max(rep.models, key=lambda m: m["win_rate"])
    assert top["model"] == "m1"
    with_m1 = [r for r in recs if "m1" in (r["model_a"], r["model_b"])]
    assert all(r["verdict"] == r["verdict_swapped"] for r in with_m1)  # a clear winner wins in both orders
    rest = [r for r in recs if "m1" not in (r["model_a"], r["model_b"])]
    assert all(r["verdict"] != r["verdict_swapped"] for r in rest)  # "always B" flips when the order flips

    def grader(text):
        return "Score: 5" if "good" in text.split("[Response]")[1] else "ok\nScore: 2"

    rub = es.run_rubric(prompts, {"m1": resp["m1"], "m2": resp["m2"]}, {"helpful": "Helps?"}, judge=grader,
                        cache=False)  # fmt: skip
    means = {(r["model"], r["criterion"]): r["mean"] for r in rub.scores}
    assert means[("m1", "helpful")] == 5 and means[("m2", "helpful")] == 2
    assert parse_verdict("**Verdict:** tie") == "tie" and parse_verdict("[[B]]") == "B"
    assert parse_verdict("no idea") is None and parse_score("Score: 9", 1, 5) is None
    with pytest.raises(InputValidationError, match="readable verdict"):
        es.run_judge(prompts, resp, judge=lambda t: "hmm", cache=False)
    with pytest.raises(InputValidationError, match="two models"):
        es.run_judge(prompts, {"m1": resp["m1"]}, judge=judge)


def test_cli_run(api, monkeypatch, tmp_path, capsys):
    from evalsuite.cli.main import main

    monkeypatch.setenv("OPENAI_BASE_URL", api + "/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    monkeypatch.setattr("evalsuite.llm_benchmarks.load_benchmark", lambda name, **kw: _items(4))
    _API.answer = "#### 1"
    out = tmp_path / "board.md"
    assert main(["run", "gsm8k", "-m", "mini=openai:m", "--limit", "4", "--no-cache", "--temperature", "0",
                 "--save-runs", str(tmp_path / "runs"), "-o", str(out)]) == 0  # fmt: skip
    assert "mini" in out.read_text()
    saved = (tmp_path / "runs" / "mini.jsonl").read_text().splitlines()
    assert len(saved) == 4 and json.loads(saved[0])["prediction"] == "#### 1"
    assert _API.seen[-1]["body"]["temperature"] == 0
