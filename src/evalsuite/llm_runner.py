"""Run a whole evaluation in one call: load a benchmark, prompt the models, score, rank.

>>> import evalsuite as es
>>> board = es.run_benchmark("gsm8k", ["openai:gpt-4o-mini", "anthropic:claude-haiku-4-5"], limit=200)
>>> print(board.summary())

and the same with a model as the judge:

>>> rep = es.run_judge(prompts, {"model-a": outs_a, "model-b": outs_b}, judge="openai:gpt-4o")
>>> rub = es.run_rubric(prompts, {"model-a": outs_a}, {"helpful": "Is it helpful?"}, judge="openai:gpt-4o")

Everything goes through :func:`run_model` (plain HTTPS, keys from environment variables, on-disk cache, retries),
so a second run costs nothing. Pairwise judgements are asked in both orders, which is what lets
:func:`judge_report` measure position bias; rubric scores are parsed from the judge's reply.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional, Union

from .core.exceptions import InputValidationError
from .core.options import as_float

__all__ = ["parse_score", "parse_verdict", "run_benchmark", "run_judge", "run_rubric"]

Model = Union[str, Callable[[str], Any]]


def _models(models: Union[Model, Sequence[Model], Mapping[str, Model]]) -> dict[str, Model]:
    if isinstance(models, Mapping):
        out = {str(k): v for k, v in models.items()}
    elif isinstance(models, str) or callable(models):
        out = {models if isinstance(models, str) else getattr(models, "__qualname__", "model"): models}
    else:
        out = {}
        for m in models:
            name = m if isinstance(m, str) else getattr(m, "__qualname__", f"model{len(out) + 1}")
            out[str(name)] = m
    if not out:
        raise InputValidationError("Give at least one model ('provider:name' or a callable).")
    return out


def run_benchmark(
    benchmark: str,
    models: Union[Model, Sequence[Model], Mapping[str, Model]],
    *,
    limit: Optional[int] = None,
    split: Optional[str] = None,
    system: Optional[str] = None,
    cache: bool = True,
    concurrency: int = 4,
    retries: int = 3,
    base_url: Optional[str] = None,
    cache_dir: Optional[str] = None,
    items: Optional[Sequence[Mapping[str, Any]]] = None,
    level: float = 0.95,
    random_state: Optional[int] = 0,
    **params: Any,
) -> Any:
    """Load ``benchmark``, run every model on it and return the :class:`Leaderboard` (accuracy with intervals,
    paired tests, rank groups, per-category scores). ``models`` is one model, a list, or ``{name: model}``;
    ``params`` (``temperature``, ``max_tokens``, …) go to the provider. ``items`` replaces the download (records
    as :func:`load_benchmark` returns them). The model outputs are in ``board.runs``.

    Code benchmarks (HumanEval, MBPP) are not run here: EvalSuite never executes model-generated code. Run
    the completions in your own sandbox and pass ``passed`` per item to :func:`leaderboard`."""
    level = as_float(level, "level", finite=False)
    from .harness import leaderboard
    from .llm_benchmarks import load_benchmark, spec
    from .llm_eval import run_model

    s = spec(benchmark)
    if s.scorer == "pass":
        raise InputValidationError(
            f"{s.name} is scored by running the generated code, which EvalSuite never does. Generate with "
            "run_model, execute in your own sandbox, then call leaderboard(..., benchmark=...) with 'passed'."
        )
    data = (
        [dict(r) for r in items]
        if items is not None
        else load_benchmark(s.name, split=split, limit=limit, cache_dir=cache_dir)
    )
    if limit is not None:
        data = data[:limit]
    if not data:
        raise InputValidationError("The benchmark has no items.")
    runs: dict[str, list[dict[str, Any]]] = {}
    for name, model in _models(models).items():
        out = run_model(
            data,
            model,
            system=system,
            cache=cache,
            concurrency=concurrency,
            retries=retries,
            base_url=base_url,
            **params,
        )
        runs[name] = [
            {**o, "prediction": o.get("prediction") or "", "category": d.get("category")}
            for o, d in zip(out, data)
        ]
    board = leaderboard(runs, benchmark=s.name, references=data, level=level, random_state=random_state)
    object.__setattr__(board, "runs", runs)
    return board


_PAIR_PROMPT = """You are an impartial judge. Compare the two responses to the user's request and decide which is
better (helpful, correct, clear). Ignore the order in which they are shown and their length.

[Request]
{prompt}

[Response A]
{a}

[Response B]
{b}

Explain briefly, then give your verdict on the last line exactly as: Verdict: A, Verdict: B or Verdict: tie"""

_RUBRIC_PROMPT = """You are a careful grader. Score the response on this criterion, from {lo} (worst) to
{hi} (best).

[Criterion: {name}]
{criterion}

[Request]
{prompt}

[Response]
{response}

Explain briefly, then give the score on the last line exactly as: Score: <number>"""


def parse_verdict(text: str) -> Optional[str]:
    """The last ``Verdict: A`` / ``B`` / ``tie`` in a judge's reply ("[[A]]" style also accepted)."""
    found = re.findall(r"verdict\s*[:=]?\s*\**\s*\[*\s*(A|B|tie)\b", str(text), flags=re.IGNORECASE)
    if not found:
        found = re.findall(r"\[\[(A|B|tie)\]\]", str(text), flags=re.IGNORECASE)
    if not found:
        return None
    v = found[-1].lower()
    return "tie" if v == "tie" else v.upper()


def parse_score(text: str, lo: float, hi: float) -> Optional[float]:
    """The last ``Score: <number>`` in a judge's reply, if it is within [lo, hi]."""
    found = re.findall(r"score\s*[:=]?\s*\**\s*(-?\d+(?:\.\d+)?)", str(text), flags=re.IGNORECASE)
    if not found:
        return None
    v = float(found[-1])
    return v if lo <= v <= hi else None


def run_judge(
    prompts: Sequence[str],
    responses: Mapping[str, Sequence[str]],
    *,
    judge: Model,
    swap: bool = True,
    template: Optional[str] = None,
    cache: bool = True,
    concurrency: int = 4,
    retries: int = 3,
    base_url: Optional[str] = None,
    level: float = 0.95,
    n_resamples: int = 1000,
    random_state: Optional[int] = 0,
    return_records: bool = False,
    **params: Any,
) -> Any:
    """Pairwise LLM-as-judge: every pair of models in ``responses`` ({model: one response per prompt}) is
    judged on every prompt by ``judge``, in both orders when ``swap`` (so position bias can be measured).
    Returns :func:`judge_report` (win rates with Wilson intervals, Bradley–Terry ratings with bootstrap
    intervals, position / length bias tests); ``return_records=True`` returns ``(report, records)``.
    Unparseable verdicts are left out with a warning (an error is raised if none could be read).
    ``template`` overrides the prompt (fields ``{prompt}``, ``{a}``, ``{b}``)."""
    level = as_float(level, "level", finite=False)
    from .judging import judge_report
    from .llm_eval import run_model

    names = list(responses)
    if len(names) < 2:
        raise InputValidationError("run_judge needs responses from at least two models.")
    n = len(prompts)
    for m in names:
        if len(responses[m]) != n:
            raise InputValidationError(f"responses[{m!r}] must have one response per prompt ({n}).")
    tpl = template or _PAIR_PROMPT
    jobs: list[tuple[int, str, str, bool]] = []
    texts: list[str] = []
    for i in range(n):
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                a, b = names[x], names[y]
                for flipped in (False, True) if swap else (False,):
                    first, second = (b, a) if flipped else (a, b)
                    jobs.append((i, a, b, flipped))
                    texts.append(tpl.format(prompt=prompts[i], a=responses[first][i], b=responses[second][i]))
    outs = run_model(texts, judge, cache=cache, concurrency=concurrency, retries=retries, base_url=base_url,
                     **params)  # fmt: skip
    judged: dict[tuple[int, str, str], dict[bool, Optional[str]]] = {}
    for (i, a, b, flipped), o in zip(jobs, outs):
        v = parse_verdict(o.get("prediction") or "")
        if v is not None and flipped and v != "tie":  # shown B-first: name the verdict by identity
            v = "B" if v == "A" else "A"
        judged.setdefault((i, a, b), {})[flipped] = v
    judge_name = judge if isinstance(judge, str) else getattr(judge, "__qualname__", "judge")
    records, unparsed = [], 0
    for (i, a, b), vs in judged.items():
        v = vs.get(False)
        if v is None:
            unparsed += 1
            continue
        rec = {"id": i, "model_a": a, "model_b": b, "verdict": v, "judge": judge_name,
               "response_a": responses[a][i], "response_b": responses[b][i]}  # fmt: skip
        if swap and vs.get(True) is not None:
            rec["verdict_swapped"] = vs[True]
        records.append(rec)
    if not records:
        raise InputValidationError("The judge's replies had no readable verdict ('Verdict: A', 'B' or 'tie').")
    if unparsed:
        import warnings

        warnings.warn(f"{unparsed} judgement(s) had no readable verdict and were left out.", stacklevel=2)
    rep = judge_report(records, level=level, n_resamples=n_resamples, random_state=random_state)
    return (rep, records) if return_records else rep


def run_rubric(
    prompts: Sequence[str],
    responses: Mapping[str, Sequence[str]],
    criteria: Mapping[str, str],
    *,
    judge: Model,
    scale: tuple[float, float] = (1, 5),
    template: Optional[str] = None,
    cache: bool = True,
    concurrency: int = 4,
    retries: int = 3,
    base_url: Optional[str] = None,
    level: float = 0.95,
    return_records: bool = False,
    **params: Any,
) -> Any:
    """Rubric grading by an LLM judge: every response of every model scored on each criterion
    ({name: description}) on ``scale`` (default 1–5). Returns :func:`rubric_report` (mean per model and
    criterion with t intervals); ``return_records=True`` returns ``(report, records)``. Replies without a
    readable score in range are left out. ``template`` overrides the prompt (fields ``{prompt}``,
    ``{response}``, ``{name}``, ``{criterion}``, ``{lo}``, ``{hi}``)."""
    level = as_float(level, "level", finite=False)
    from .judging import rubric_report
    from .llm_eval import run_model

    if not criteria:
        raise InputValidationError("criteria must name at least one criterion.")
    lo, hi = float(scale[0]), float(scale[1])
    if not lo < hi:
        raise InputValidationError("scale must be (low, high) with low < high.")
    n = len(prompts)
    tpl = template or _RUBRIC_PROMPT
    jobs, texts = [], []
    for m, outs in responses.items():
        if len(outs) != n:
            raise InputValidationError(f"responses[{m!r}] must have one response per prompt ({n}).")
        for i in range(n):
            for cname, desc in criteria.items():
                jobs.append((i, str(m), str(cname)))
                texts.append(tpl.format(prompt=prompts[i], response=outs[i], name=cname, criterion=desc,
                                        lo=f"{lo:g}", hi=f"{hi:g}"))  # fmt: skip
    outs_ = run_model(texts, judge, cache=cache, concurrency=concurrency, retries=retries, base_url=base_url,
                      **params)  # fmt: skip
    records = []
    for (i, m, cname), o in zip(jobs, outs_):
        s = parse_score(o.get("prediction") or "", lo, hi)
        if s is not None:
            records.append({"id": i, "model": m, "criterion": cname, "score": s})
    if not records:
        raise InputValidationError("The judge's replies had no readable score ('Score: <number>').")
    rep = rubric_report(records, level=level)
    return (rep, records) if return_records else rep
