"""Robustness and reliability (v0.5.0): adversarial, paraphrase, noise, out-of-distribution and distribution
shift, counterfactual invariance, response stability, failures and recovery, prompt sensitivity and long-
context truncation.

Module notes and examples: docs/modules.md#evalsuitellmsysrobustness.
"""

from __future__ import annotations

import string
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from typing import Any, Optional

import numpy as np

from ..core.exceptions import InputValidationError
from ..core.options import as_float, make_rng
from ..core.registry import metric
from ..core.result import MetricResult
from ..core.validation import labels_of, numeric
from ._common import bools, floats, group_agreement, lists_of, rate, same_length, seq

__all__ = [
    "add_typos",
    "adversarial_robustness",
    "contradiction_rate",
    "distribution_shift_drop",
    "error_rate",
    "invariance_violation_rate",
    "noise_robustness",
    "ood_accuracy",
    "paraphrase_consistency",
    "prompt_sensitivity",
    "recovery_success_rate",
    "response_stability",
    "truncation_sensitivity",
]

_C = "robustness"


def _pair(clean: Any, perturbed: Any, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    c, p = bools(clean, a), bools(perturbed, b)
    same_length((a, c), (b, p))
    return c, p


def _drop_result(
    metric: str, name: str, c: np.ndarray, p: np.ndarray, extra: Optional[dict[str, Any]] = None
) -> MetricResult:
    ca, pa = float(c.mean()), float(p.mean())
    flipped = int((c & ~p).sum())
    params = {
        "clean_accuracy": ca,
        "perturbed_accuracy": pa,
        "absolute_drop": ca - pa,
        "relative_drop": (ca - pa) / ca if ca > 0 else float("nan"),
        "flip_rate": flipped / int(c.sum()) if c.any() else float("nan"),
        "n": int(c.size),
        **(extra or {}),
    }
    return MetricResult(metric, name, pa, params)


@metric("robustness")
def adversarial_robustness(clean_correct: Any, adversarial_correct: Any) -> MetricResult:
    c, p = _pair(clean_correct, adversarial_correct, "clean_correct", "adversarial_correct")
    r = _drop_result("adversarial_robustness", "Robust accuracy", c, p)
    return MetricResult(r.metric, r.name, r.value, {**r.params, "attack_success_rate": r.params["flip_rate"]})


@metric("robustness")
def noise_robustness(clean_correct: Any, noisy_correct: Any) -> MetricResult:
    c, p = _pair(clean_correct, noisy_correct, "clean_correct", "noisy_correct")
    return _drop_result("noise_robustness", "Noisy-input accuracy", c, p)


def add_typos(texts: Any, *, rate: float = 0.05, random_state: Optional[int] = None) -> list[str]:
    """Introduce character-level typos into each text: each letter is perturbed with probability ``rate`` by a
    swap with its neighbour, deletion, insertion or substitution (equally likely). Reproducible with
    ``random_state``."""
    rate = as_float(rate, "rate", finite=False)
    items = seq(texts, "texts")
    if not 0 <= rate <= 1:
        raise InputValidationError("rate must be in [0, 1].")
    rng = make_rng(random_state)
    letters = string.ascii_lowercase
    out = []
    for i, t in enumerate(items):
        if not isinstance(t, str):
            raise InputValidationError(f"texts[{i}] must be a string.")
        chars = list(t)
        j = 0
        res: list[str] = []
        while j < len(chars):
            ch = chars[j]
            if ch.isalpha() and rng.random() < rate:
                op = int(rng.integers(4))
                if op == 0 and j + 1 < len(chars):
                    res += [chars[j + 1], ch]
                    j += 2
                    continue
                if op == 1:
                    j += 1
                    continue
                if op == 2:
                    res += [ch, letters[int(rng.integers(26))]]
                else:
                    res.append(letters[int(rng.integers(26))])
            else:
                res.append(ch)
            j += 1
        out.append("".join(res))
    return out


def _norm(v: Any, normalize: Optional[Callable[[Any], Any]]) -> Any:
    if normalize is not None:
        return normalize(v)
    return " ".join(v.lower().split()) if isinstance(v, str) else v


@metric("robustness")
def paraphrase_consistency(answers: Any, *, normalize: Optional[Callable[[Any], Any]] = None) -> MetricResult:
    """``answers``: per item, the answers to each paraphrase (at least two). Strings are compared after
    lower-casing and whitespace normalisation unless ``normalize`` is given."""
    rows = lists_of(answers, "answers")
    if any(len(r) < 2 for r in rows):
        raise InputValidationError("Every item needs answers to at least two paraphrases.")
    normed = [[_norm(a, normalize) for a in r] for r in rows]
    native = group_agreement(normed)
    if native is not None:
        full = [st[0] for st in native[0]]
        pair = [st[1] / st[2] for st in native[0]]
    else:
        full, pair = [], []
        for v in normed:
            full.append(all(x == v[0] for x in v))
            pair.append(np.mean([x == y for x, y in combinations(v, 2)]))
    return MetricResult(
        "paraphrase_consistency",
        "Paraphrase consistency",
        float(np.mean(full)),
        {"pairwise_agreement": float(np.mean(pair)), "n_items": len(rows)},
    )


@metric("robustness")
def ood_accuracy(correct: Any, is_ood: Any) -> MetricResult:
    c, o = _pair(correct, is_ood, "correct", "is_ood")
    if not o.any() or o.all():
        raise InputValidationError("Need both in-distribution and out-of-distribution examples.")
    ood, ind = float(c[o].mean()), float(c[~o].mean())
    return MetricResult(
        "ood_accuracy",
        "Out-of-distribution accuracy",
        ood,
        {"id_accuracy": ind, "gap": ind - ood, "n_ood": int(o.sum()), "n_id": int((~o).sum())},
    )


@metric("robustness")
def distribution_shift_drop(source_scores: Any, target_scores: Any) -> MetricResult:
    s = floats(source_scores, "source_scores")
    t = floats(target_scores, "target_scores")
    from .. import _stats as stats

    drop = float(s.mean() - t.mean())
    if s.size > 1 and t.size > 1:
        vs, vt = s.var(ddof=1) / s.size, t.var(ddof=1) / t.size
        se = float(np.sqrt(vs + vt))
        dof = (vs + vt) ** 2 / (vs**2 / (s.size - 1) + vt**2 / (t.size - 1)) if vs + vt > 0 else np.inf
        q = float(stats.t.ppf(0.975, dof)) if np.isfinite(dof) else 1.959963984540054
        ci = (drop - q * se, drop + q * se)
    else:
        ci = (float("nan"), float("nan"))
    return MetricResult(
        "distribution_shift_drop",
        "Distribution-shift performance drop",
        drop,
        {
            "source_mean": float(s.mean()),
            "target_mean": float(t.mean()),
            "relative_drop": drop / float(s.mean()) if s.mean() != 0 else float("nan"),
            "ci_low": ci[0],
            "ci_high": ci[1],
        },
    )


@metric("robustness")
def invariance_violation_rate(
    original_predictions: Any,
    counterfactual_predictions: Any,
    *,
    normalize: Optional[Callable[[Any], Any]] = None,
    groups: Optional[Sequence[Any]] = None,
) -> MetricResult:
    o = seq(original_predictions, "original_predictions")
    c = seq(counterfactual_predictions, "counterfactual_predictions")
    same_length(("original_predictions", o), ("counterfactual_predictions", c))
    flags = np.array([_norm(a, normalize) != _norm(b, normalize) for a, b in zip(o, c)])
    extra: dict[str, Any] = {"counterfactual_consistency": 1 - float(flags.mean())}
    if groups is not None:
        from ._common import by_group

        extra["by_group"] = by_group(flags.astype(float), groups)
    return rate("invariance_violation_rate", "Invariance violation rate", flags, extra)


@metric("robustness")
def response_stability(samples: Any, *, normalize: Optional[Callable[[Any], Any]] = None) -> MetricResult:
    rows = lists_of(samples, "samples")
    if any(len(r) < 2 for r in rows):
        raise InputValidationError("Every prompt needs at least two samples.")
    normed = [[_norm(a, normalize) for a in r] for r in rows]
    native = group_agreement(normed)
    if native is not None:
        pair = [st[1] / st[2] for st in native[0]]
        unanimous = [st[0] for st in native[0]]
        modal = [st[3] / len(v) for st, v in zip(native[0], normed)]
    else:
        pair, unanimous, modal = [], [], []
        for v in normed:
            pair.append(np.mean([x == y for x, y in combinations(v, 2)]))
            unanimous.append(all(x == v[0] for x in v))
            modal.append(Counter(map(repr, v)).most_common(1)[0][1] / len(v))
    return MetricResult(
        "response_stability",
        "Response stability",
        float(np.mean(pair)),
        {
            "unanimous_rate": float(np.mean(unanimous)),
            "modal_share": float(np.mean(modal)),
            "n_prompts": len(rows),
        },
    )


_NLI = {"contradiction", "entailment", "neutral"}


@metric("robustness")
def contradiction_rate(pair_labels: Any) -> MetricResult:
    """``pair_labels``: per compared pair, ``"contradiction"``, ``"entailment"`` or ``"neutral"`` (or a list of
    such labels per prompt; all pairs are pooled)."""
    items = seq(pair_labels, "pair_labels")
    flat = []
    for i, v in enumerate(items):
        for lab in v if isinstance(v, (list, tuple)) else [v]:
            if not isinstance(lab, str) or lab not in _NLI:
                raise InputValidationError(f"pair_labels[{i}] must be one of {sorted(_NLI)}; got {lab!r}.")
            flat.append(lab == "contradiction")
    if not flat:
        raise InputValidationError("pair_labels contains no pairs.")
    return rate("contradiction_rate", "Contradiction rate", np.array(flat))


@metric("robustness")
def error_rate(statuses: Any, *, ok: Sequence[Any] = ("ok", "success", 200, True)) -> MetricResult:
    """``statuses``: one status per request (``"ok"``, ``"error"``, ``"timeout"``, an HTTP code, ...). Values in
    ``ok`` count as success."""
    items = labels_of(seq(statuses, "statuses"), "statuses")
    oks = set(ok)
    fail = np.array([s not in oks for s in items])
    counts = Counter(str(s) for s in items if s not in oks)
    n = len(items)
    return rate(
        "error_rate",
        "Failure rate",
        fail,
        {"by_status": {k: v / n for k, v in sorted(counts.items())}, "timeout_rate": counts.get("timeout", 0) / n},
    )


@metric("robustness")
def recovery_success_rate(failed: Any, recovered: Any) -> MetricResult:
    f, r = _pair(failed, recovered, "failed", "recovered")
    if (r & ~f).any():
        raise InputValidationError("recovered is True for an episode where failed is False.")
    if not f.any():
        raise InputValidationError("No episode failed: the recovery rate is undefined.")
    return rate("recovery_success_rate", "Recovery success rate", r[f], {"failure_rate": float(f.mean())})


@metric("robustness")
def prompt_sensitivity(correct_by_template: Any) -> MetricResult:
    """``correct_by_template``: mapping template name -> per-example correctness (or scores), the same examples
    under every template; or a 2-D array (templates × examples)."""
    if isinstance(correct_by_template, Mapping):
        names = [str(k) for k in correct_by_template]
        mat = [floats(numeric(v, "v"), f"correct_by_template[{k!r}]") for k, v in correct_by_template.items()]
    else:
        arr = numeric(correct_by_template, "correct_by_template")
        if arr.ndim != 2:
            raise InputValidationError(
                "correct_by_template must be a mapping or a 2-D array (templates × examples)."
            )
        names = [str(i) for i in range(arr.shape[0])]
        mat = [floats(row, f"correct_by_template[{i}]") for i, row in enumerate(arr)]
    if len(mat) < 2:
        raise InputValidationError("Need at least two prompt templates.")
    if len({m.size for m in mat}) != 1:
        raise InputValidationError("Every template must be scored on the same examples.")
    acc = np.array([m.mean() for m in mat])
    per_example = np.vstack(mat)
    flips = float(np.mean(per_example.max(0) != per_example.min(0)))
    return MetricResult(
        "prompt_sensitivity",
        "Prompt sensitivity (spread)",
        float(acc.max() - acc.min()),
        {
            "std": float(acc.std(ddof=1)),
            "worst": float(acc.min()),
            "best": float(acc.max()),
            "mean": float(acc.mean()),
            "by_template": dict(zip(names, acc.tolist())),
            "example_disagreement_rate": flips,
        },
    )


@metric("robustness")
def truncation_sensitivity(correct: Any, context_lengths: Any) -> MetricResult:
    c = floats(numeric(seq(correct, "correct"), "correct"), "correct")
    lens = floats(context_lengths, "context_lengths", lo=1)
    same_length(("correct", c), ("context_lengths", lens))
    levels = np.unique(lens)
    if levels.size < 2:
        raise InputValidationError("Need at least two distinct context lengths.")
    acc = np.array([c[lens == v].mean() for v in levels])
    x = np.log2(levels)
    slope = float(np.polyfit(x, acc, 1)[0])
    return MetricResult(
        "truncation_sensitivity",
        "Accuracy slope per doubling of context",
        slope,
        {
            "by_length": {str(int(v) if float(v).is_integer() else v): float(a) for v, a in zip(levels, acc)},
            "drop_shortest_to_longest": float(acc[0] - acc[-1]),
        },
    )
