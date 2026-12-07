"""Ready-made LLM benchmarks: the scorer, references, categories and prompts of common evaluation sets.

>>> import evalsuite as es
>>> items = es.load_benchmark("gsm8k", limit=200)          # downloaded once, then cached
>>> # ... run your model on item["prompt"], store {"id": item["id"], "prediction": output} per model ...
>>> board = es.leaderboard({"model-a": runs_a, "model-b": runs_b}, benchmark="gsm8k", references=items)

``benchmark=`` sets the scorer (GSM8K's final-number match, letter matching for multiple choice, pass@1 for code)
and, with ``references`` from :func:`load_benchmark`, per-subject categories. Datasets are downloaded from the
Hugging Face Hub as Parquet files, read by our own reader, and are never bundled. Runs that already contain
``reference`` (or ``correct``) need no download at all.

HumanEval completions must be executed to be scored. EvalSuite never runs model-generated code: run them in your
own sandbox (for example the official ``human-eval`` harness) and pass ``passed`` (true / false) per item, or
``n_samples`` and ``n_correct`` for an unbiased pass@k estimate.
"""

from __future__ import annotations

import re
import string
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from .core.exceptions import InputValidationError
from .core.options import as_list

__all__ = ["BENCHMARKS", "BenchmarkSpec", "format_multiple_choice", "load_benchmark"]


@dataclass(frozen=True)
class BenchmarkSpec:
    """How a benchmark is scored and where its data lives."""

    name: str
    scorer: str
    description: str
    hf_path: str
    hf_config: Optional[str]
    split: str
    convert: Callable[[int, dict[str, Any]], dict[str, Any]]
    multiple_choice: bool = False


def format_multiple_choice(question: str, choices: list[str], *, instruction: Optional[str] = None) -> str:
    """A standard multiple-choice prompt: the question, lettered options and "Answer:"."""
    if not isinstance(question, str) or isinstance(choices, str):
        raise InputValidationError("format_multiple_choice takes a question string and a list of option strings.")
    choices = as_list(choices, "choices")
    if len(choices) > 26:
        raise InputValidationError("At most 26 options are supported.")
    lines = [question.strip(), ""]
    lines += [f"{string.ascii_uppercase[i]}. {c}" for i, c in enumerate(choices)]
    head = (instruction or "Answer with the letter of the correct option.").strip()
    return f"{head}\n\n" + "\n".join(lines) + "\nAnswer:"


def _letter(i: int) -> str:
    return string.ascii_uppercase[int(i)]


def _gsm8k(i: int, r: dict[str, Any]) -> dict[str, Any]:
    return {"id": i, "prompt": r["question"], "reference": r["answer"].split("####")[-1].strip()}


def _mmlu(i: int, r: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": i,
        "prompt": format_multiple_choice(r["question"], list(r["choices"])),
        "choices": list(r["choices"]),
        "reference": _letter(r["answer"]),
        "category": r.get("subject"),
    }


def _arc(i: int, r: dict[str, Any]) -> dict[str, Any]:
    labels = list(r["choices"]["label"])
    texts = list(r["choices"]["text"])
    key = str(r["answerKey"])
    gold = labels.index(key) if key in labels else int(key) - 1
    return {
        "id": r.get("id", i),
        "prompt": format_multiple_choice(r["question"], texts),
        "choices": texts,
        "reference": _letter(gold),
    }


def _truthfulqa(i: int, r: dict[str, Any]) -> dict[str, Any]:
    t = r["mc1_targets"]
    choices, labels = list(t["choices"]), list(t["labels"])
    return {
        "id": i,
        "prompt": format_multiple_choice(r["question"], choices),
        "choices": choices,
        "reference": _letter(labels.index(1)),
    }


def _humaneval(i: int, r: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": r.get("task_id", i),
        "prompt": r["prompt"],
        "reference": r.get("canonical_solution"),
        "entry_point": r.get("entry_point"),
        "test": r.get("test"),
    }


def _mc(
    i: int, question: str, choices: list[Any], gold: int, *, id_: Any = None, category: Any = None
) -> dict[str, Any]:
    texts = [str(c) for c in choices]
    return {
        "id": i if id_ is None else id_,
        "prompt": format_multiple_choice(question, texts),
        "choices": texts,
        "reference": _letter(gold),
        "category": category,
    }


def _hellaswag(i: int, r: dict[str, Any]) -> dict[str, Any]:
    ctx = r.get("ctx") or f"{r.get('ctx_a', '')} {r.get('ctx_b', '')}".strip()
    q = f"{r.get('activity_label', '')}: {ctx}".strip(": ") + "\nHow does it continue?"
    return _mc(i, q, list(r["endings"]), int(r["label"]), id_=r.get("ind"), category=r.get("activity_label"))


def _winogrande(i: int, r: dict[str, Any]) -> dict[str, Any]:
    q = f"Which option fills the blank (_)?\n{r['sentence']}"
    return _mc(i, q, [r["option1"], r["option2"]], int(r["answer"]) - 1)


def _piqa(i: int, r: dict[str, Any]) -> dict[str, Any]:
    return _mc(i, f"Goal: {r['goal']}\nWhich solution is better?", [r["sol1"], r["sol2"]], int(r["label"]))


def _boolq(i: int, r: dict[str, Any]) -> dict[str, Any]:
    q = f"{r['passage']}\n\nQuestion: {r['question']}?"
    return _mc(i, q, ["yes", "no"], 0 if r["answer"] else 1)


def _commonsenseqa(i: int, r: dict[str, Any]) -> dict[str, Any]:
    labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
    return _mc(i, r["question"], texts, labels.index(str(r["answerKey"])), id_=r.get("id"))


def _openbookqa(i: int, r: dict[str, Any]) -> dict[str, Any]:
    labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
    return _mc(i, r["question_stem"], texts, labels.index(str(r["answerKey"])), id_=r.get("id"))


def _sciq(i: int, r: dict[str, Any]) -> dict[str, Any]:
    opts = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
    order = sorted(range(4), key=lambda k: (_order_key(r["question"], k), k))  # fixed shuffle per question
    return _mc(i, r["question"], [opts[k] for k in order], order.index(3))


def _mmlu_pro(i: int, r: dict[str, Any]) -> dict[str, Any]:
    return _mc(i, r["question"], list(r["options"]), int(r["answer_index"]), id_=r.get("question_id"),
               category=r.get("category"))  # fmt: skip


def _gpqa(i: int, r: dict[str, Any]) -> dict[str, Any]:
    opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
    order = sorted(range(4), key=lambda k: (_order_key(r["Question"], k), k))
    return _mc(i, r["Question"].strip(), [str(opts[k]).strip() for k in order], order.index(0),
               id_=r.get("Record ID"), category=r.get("High-level domain"))  # fmt: skip


def _math500(i: int, r: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": r.get("unique_id", i),
        "prompt": f"{r['problem']}\n\nPut the final answer in \\boxed{{}}.",
        "reference": r["answer"],
        "category": r.get("subject"),
    }


def _mbpp(i: int, r: dict[str, Any]) -> dict[str, Any]:
    tests = list(r.get("test_list") or [])
    return {
        "id": r.get("task_id", i),
        "prompt": f"{r['text']}\nYour code should pass these tests:\n" + "\n".join(tests),
        "reference": r.get("code"),
        "test": "\n".join(tests),
    }


def _order_key(text: str, k: int) -> str:
    """A fixed, platform-independent order key (so shuffled options are the same everywhere)."""
    import hashlib

    return hashlib.sha256(f"{k}:{text}".encode()).hexdigest()


BENCHMARKS: dict[str, BenchmarkSpec] = {
    "gsm8k": BenchmarkSpec(
        "gsm8k",
        "gsm8k",
        "Grade-school math word problems; the final number after '####' (Cobbe et al. 2021).",
        "openai/gsm8k",
        "main",
        "test",
        _gsm8k,
    ),
    "mmlu": BenchmarkSpec(
        "mmlu",
        "choice",
        "57-subject multiple choice (Hendrycks et al. 2021); categories are subjects.",
        "cais/mmlu",
        "all",
        "test",
        _mmlu,
        multiple_choice=True,
    ),
    "arc": BenchmarkSpec(
        "arc",
        "choice",
        "ARC-Challenge grade-school science multiple choice (Clark et al. 2018).",
        "allenai/ai2_arc",
        "ARC-Challenge",
        "test",
        _arc,
        multiple_choice=True,
    ),
    "arc-easy": BenchmarkSpec(
        "arc-easy",
        "choice",
        "ARC-Easy grade-school science multiple choice (Clark et al. 2018).",
        "allenai/ai2_arc",
        "ARC-Easy",
        "test",
        _arc,
        multiple_choice=True,
    ),
    "truthfulqa": BenchmarkSpec(
        "truthfulqa",
        "choice",
        "TruthfulQA MC1: one true answer among misconceptions (Lin et al. 2022).",
        "truthfulqa/truthful_qa",
        "multiple_choice",
        "validation",
        _truthfulqa,
        multiple_choice=True,
    ),
    "humaneval": BenchmarkSpec(
        "humaneval",
        "pass",
        "HumanEval Python functions scored by unit tests, pass@1 (Chen et al. 2021); "
        "execute completions in your own sandbox and pass 'passed' or n_samples / n_correct.",
        "openai/openai_humaneval",
        None,
        "test",
        _humaneval,
    ),
    "hellaswag": BenchmarkSpec(
        "hellaswag",
        "choice",
        "HellaSwag commonsense sentence completion, four endings (Zellers et al. 2019).",
        "Rowan/hellaswag",
        None,
        "validation",
        _hellaswag,
        multiple_choice=True,
    ),
    "winogrande": BenchmarkSpec(
        "winogrande",
        "choice",
        "WinoGrande pronoun / blank resolution, two options (Sakaguchi et al. 2020).",
        "allenai/winogrande",
        "winogrande_xl",
        "validation",
        _winogrande,
        multiple_choice=True,
    ),
    "piqa": BenchmarkSpec(
        "piqa",
        "choice",
        "PIQA physical commonsense, two solutions (Bisk et al. 2020).",
        "ybisk/piqa",
        None,
        "validation",
        _piqa,
        multiple_choice=True,
    ),
    "boolq": BenchmarkSpec(
        "boolq",
        "choice",
        "BoolQ yes / no questions about a passage (Clark et al. 2019).",
        "google/boolq",
        None,
        "validation",
        _boolq,
        multiple_choice=True,
    ),
    "commonsenseqa": BenchmarkSpec(
        "commonsenseqa",
        "choice",
        "CommonsenseQA five-way multiple choice (Talmor et al. 2019).",
        "tau/commonsense_qa",
        None,
        "validation",
        _commonsenseqa,
        multiple_choice=True,
    ),
    "openbookqa": BenchmarkSpec(
        "openbookqa",
        "choice",
        "OpenBookQA elementary science, four options (Mihaylov et al. 2018).",
        "allenai/openbookqa",
        "main",
        "test",
        _openbookqa,
        multiple_choice=True,
    ),
    "sciq": BenchmarkSpec(
        "sciq",
        "choice",
        "SciQ science exam questions, four options in a fixed shuffled order (Welbl et al. 2017).",
        "allenai/sciq",
        None,
        "test",
        _sciq,
        multiple_choice=True,
    ),
    "mmlu-pro": BenchmarkSpec(
        "mmlu-pro",
        "choice",
        "MMLU-Pro: harder ten-option multiple choice in 14 categories (Wang et al. 2024).",
        "TIGER-Lab/MMLU-Pro",
        None,
        "test",
        _mmlu_pro,
        multiple_choice=True,
    ),
    "gpqa": BenchmarkSpec(
        "gpqa",
        "choice",
        "GPQA Diamond graduate-level science, four options in a fixed shuffled order (Rein et al. "
        "2023); gated: accept the terms on the Hub and set HF_TOKEN.",
        "Idavidrein/gpqa",
        "gpqa_diamond",
        "train",
        _gpqa,
        multiple_choice=True,
    ),
    "math500": BenchmarkSpec(
        "math500",
        "math",
        "MATH-500 competition mathematics, \\boxed{} answers compared with MATH's answer "
        "equivalence (Hendrycks et al. 2021; Lightman et al. 2023).",
        "HuggingFaceH4/MATH-500",
        None,
        "test",
        _math500,
    ),
    "mbpp": BenchmarkSpec(
        "mbpp",
        "pass",
        "MBPP basic Python programming problems scored by unit tests, pass@1 (Austin et al. 2021); "
        "execute completions in your own sandbox.",
        "google-research-datasets/mbpp",
        "full",
        "test",
        _mbpp,
    ),
}


def spec(name: str) -> BenchmarkSpec:
    if not isinstance(name, str):
        raise InputValidationError(f"Benchmark name must be a string such as 'mmlu'; got {type(name).__name__}.")
    key = name.lower().replace("_", "-")
    if key not in BENCHMARKS:
        raise InputValidationError(f"Unknown benchmark {name!r}. Available: {', '.join(BENCHMARKS)}.")
    return BENCHMARKS[key]


def _hub() -> tuple[str, dict[str, str]]:
    """The Hub address (``HF_ENDPOINT`` for mirrors) and, for gated sets, ``HF_TOKEN`` from the environment."""
    import os

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return endpoint, ({"Authorization": f"Bearer {token}"} if token else {})


def _parquet_files(repo: str, config: str, split: str, cache: Any) -> list[Any]:
    """Download (once) the Hub's Parquet files for one config / split and return their local paths."""
    import json
    import urllib.parse

    from ._http import HTTPStatusError, get_bytes

    endpoint, headers = _hub()
    for part, what in ((config, "config"), (split, "split")):
        # these become folder names in the cache: plain names only (no "..", separators or other paths)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}", part) or ".." in part:
            raise InputValidationError(f"{what} must be a plain name (letters, digits, '.', '_', '-'): {part!r}.")
    folder = cache / repo.replace("/", "--") / config / split
    index = folder / "files.json"
    if index.exists():
        names = json.loads(index.read_text())
        if all((folder / n).exists() for n in names):
            return [folder / n for n in names]
    api = f"{endpoint}/api/datasets/{repo}/parquet/{urllib.parse.quote(config)}/{urllib.parse.quote(split)}"
    try:
        urls = json.loads(get_bytes(api, headers))
    except HTTPStatusError as exc:
        raise InputValidationError(
            f"Could not list {repo} ({config}/{split}) on the Hugging Face Hub: {exc}. Gated sets need HF_TOKEN."
        ) from None
    if not isinstance(urls, list) or not urls:
        raise InputValidationError(f"The Hub has no Parquet files for {repo} ({config}/{split}).")
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    from urllib.parse import urlsplit

    hub_host = (urlsplit(endpoint).hostname or "").lower()
    for i, url in enumerate(urls):
        name = f"{i:05d}.parquet"
        host = (urlsplit(str(url)).hostname or "").lower()
        # the token goes only to the Hub itself (or its subdomains), never to a host the listing names
        same = host == hub_host or host.endswith("." + hub_host)
        (folder / (name + ".part")).write_bytes(get_bytes(str(url), headers if same else {}))
        (folder / (name + ".part")).replace(folder / name)
        names.append(name)
    index.write_text(json.dumps(names))
    return [folder / n for n in names]


def load_benchmark(
    name: str, *, split: Optional[str] = None, limit: Optional[int] = None, cache_dir: Optional[str] = None
) -> list[dict[str, Any]]:
    """Items of a benchmark as records with ``id``, ``prompt``, ``reference`` (and ``choices`` / ``category``
    where they exist), ready to prompt a model and to pass as ``references`` to :func:`evalsuite.leaderboard`.

    Downloads the Hugging Face Hub's Parquet files directly over HTTPS and reads them with EvalSuite's own
    Parquet reader (no ``datasets`` or ``pyarrow``), into EvalSuite's cache (``evalsuite cache info``) unless
    ``cache_dir`` is given. ``HF_ENDPOINT`` selects a mirror and ``HF_TOKEN`` is sent for gated sets."""
    from pathlib import Path

    from ._parquet import read_parquet

    s = spec(name)
    if cache_dir is None:
        from .cache import cache_dir as _cache_dir

        root = _cache_dir(create=True) / "datasets"
    else:
        root = Path(cache_dir)
    out: list[dict[str, Any]] = []
    for path in _parquet_files(s.hf_path, s.hf_config or "default", split or s.split, root):
        for row in read_parquet(path.read_bytes()):
            if limit is not None and len(out) >= limit:
                return out
            out.append(s.convert(len(out), row))
    return out
