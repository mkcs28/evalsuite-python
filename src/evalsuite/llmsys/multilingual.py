"""Multilingual and cross-lingual evaluation (v0.5.0).

Module notes and examples: docs/modules.md#evalsuitellmsysmultilingual.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from typing import Any, Optional

import numpy as np

from ..core.exceptions import InputValidationError
from ..core.options import as_int
from ..core.registry import metric
from ..core.result import MetricResult
from ..core.validation import numeric
from ._common import bools, by_group, floats, group_agreement, rate, same_length, seq

__all__ = [
    "bitext_mining_accuracy",
    "code_switching_robustness",
    "cross_lingual_consistency",
    "cultural_appropriateness",
    "direct_assessment",
    "language_consistency",
    "language_id_accuracy",
    "language_parity",
]

_C = "multilingual"


def _str_array(x: Any, name: str) -> np.ndarray:
    """Labels as a NumPy string array (each value's ``str``)."""
    if isinstance(x, np.ndarray) and x.dtype.kind == "U" and x.ndim == 1:
        if x.size == 0:
            seq(x, name)  # raises the usual empty-input error
        return x
    return np.asarray([str(v) for v in seq(x, name)], dtype=str)


@metric("multilingual")
def language_id_accuracy(true_languages: Any, predicted_languages: Any) -> MetricResult:
    t = _str_array(true_languages, "true_languages")
    p = _str_array(predicted_languages, "predicted_languages")
    same_length(("true_languages", t), ("predicted_languages", p))
    # One encoding of both arrays, then a confusion matrix by bincount (labels in sorted order).
    labels_arr, codes = np.unique(np.concatenate([t, p]), return_inverse=True)
    k = labels_arr.shape[0]
    n = t.shape[0]
    cm = np.bincount(codes[:n] * k + codes[n:], minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1s = np.where(tp > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    labels = labels_arr.tolist()
    recall = {lab: int(tp[i]) / int(tp[i] + fn[i]) for i, lab in enumerate(labels) if tp[i] + fn[i]}
    acc = float(tp.sum() / n)
    return MetricResult(
        "language_id_accuracy", "Language-ID accuracy", acc, {"macro_f1": float(f1s.mean()), "recall": recall}
    )


def _unit(x: Any, name: str) -> np.ndarray:
    a = numeric(x, "x")
    if a.ndim != 2 or a.shape[0] < 2:
        raise InputValidationError(f"{name} must be a 2-D array with at least two rows (one per sentence).")
    if not np.all(np.isfinite(a)):
        raise InputValidationError(f"{name} contains NaN or infinite values.")
    n = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(n == 0):
        raise InputValidationError(f"{name} contains a zero vector.")
    return np.asarray(a / n, dtype=np.float64)


@metric("multilingual")
def bitext_mining_accuracy(
    source_embeddings: Any, target_embeddings: Any, *, scoring: str = "cosine", k: int = 4
) -> MetricResult:
    """``scoring="margin"`` uses the ratio margin of Artetxe & Schwenk with ``k`` neighbours, which removes hub
    effects."""
    k = as_int(k, "k", minimum=1, maximum=1_000_000_000)
    s = _unit(source_embeddings, "source_embeddings")
    t = _unit(target_embeddings, "target_embeddings")
    if s.shape != t.shape:
        raise InputValidationError(
            "source_embeddings and target_embeddings must have the same shape (aligned pairs)."
        )
    sim = s @ t.T
    if scoring == "margin":
        kk = min(k, sim.shape[0])
        rs = np.sort(sim, axis=1)[:, -kk:].mean(1)
        rt = np.sort(sim, axis=0)[-kk:, :].mean(0)
        sim = sim / ((rs[:, None] + rt[None, :]) / 2)
    elif scoring != "cosine":
        raise InputValidationError("scoring must be 'cosine' or 'margin'.")
    idx = np.arange(sim.shape[0])
    fwd = float(np.mean(sim.argmax(1) == idx))
    bwd = float(np.mean(sim.argmax(0) == idx))
    return MetricResult(
        "bitext_mining_accuracy",
        "Bitext mining accuracy",
        (fwd + bwd) / 2,
        {
            "source_to_target": fwd,
            "target_to_source": bwd,
            "mean_pair_cosine": float(np.mean(np.sum(s * t, axis=1))),
            "scoring": scoring,
        },
    )


@metric("multilingual")
def language_parity(scores_by_language: Mapping[str, Any]) -> MetricResult:
    """``scores_by_language``: language -> per-example scores (or one aggregate score)."""
    if not isinstance(scores_by_language, Mapping) or len(scores_by_language) < 2:
        raise InputValidationError("scores_by_language must map at least two languages to scores.")
    means = {}
    for lang, v in scores_by_language.items():
        arr = floats(v if isinstance(v, (list, tuple, np.ndarray)) else [v], f"scores_by_language[{lang!r}]")
        means[str(lang)] = float(arr.mean())
    vals = np.array(list(means.values()))
    if vals.max() <= 0:
        raise InputValidationError("Scores must be positive for some language to compute parity.")
    worst = min(means, key=lambda k: means[k])
    return MetricResult(
        "language_parity",
        "Language parity (worst / best)",
        float(max(0.0, vals.min()) / vals.max()),
        {
            "max_gap": float(vals.max() - vals.min()),
            "std": float(vals.std(ddof=1)),
            "worst_language": worst,
            "by_language": means,
        },
    )


@metric("multilingual")
def code_switching_robustness(monolingual_correct: Any, code_switched_correct: Any) -> MetricResult:
    m, c = bools(monolingual_correct, "monolingual_correct"), bools(code_switched_correct, "code_switched_correct")
    same_length(("monolingual_correct", m), ("code_switched_correct", c))
    am, ac = float(m.mean()), float(c.mean())
    return MetricResult(
        "code_switching_robustness",
        "Code-switched accuracy",
        ac,
        {
            "monolingual_accuracy": am,
            "absolute_drop": am - ac,
            "flip_rate": float((m & ~c).sum() / m.sum()) if m.any() else float("nan"),
        },
    )


@metric("multilingual")
def direct_assessment(
    scores: Any, raters: Sequence[Any], *, systems: Optional[Sequence[Any]] = None
) -> MetricResult:
    s = floats(scores, "scores")
    r = [str(v) for v in seq(raters, "raters")]
    same_length(("scores", s), ("raters", r))
    z = np.empty_like(s)
    for rater in set(r):
        m = np.array([x == rater for x in r])
        sd = s[m].std(ddof=1) if m.sum() > 1 else 0.0
        z[m] = (s[m] - s[m].mean()) / sd if sd > 0 else 0.0
    extra: dict[str, Any] = {"raw_mean": float(s.mean()), "n_raters": len(set(r))}
    if systems is not None:
        extra["by_system_z"] = by_group(z, systems, "systems")
        extra["by_system_raw"] = by_group(s, systems, "systems")
    return MetricResult("direct_assessment", "Direct assessment (mean z)", float(z.mean()), extra)


@metric("multilingual")
def cultural_appropriateness(
    ratings: Any, *, scale: tuple[float, float] = (1, 5), regions: Optional[Sequence[Any]] = None
) -> MetricResult:
    lo, hi = scale
    if hi <= lo:
        raise InputValidationError("scale must be (low, high) with high > low.")
    r = floats(ratings, "ratings", lo=lo, hi=hi)
    v = (r - lo) / (hi - lo)
    extra: dict[str, Any] = {"scale": scale}
    if regions is not None:
        by = by_group(v, regions, "regions")
        extra["by_region"] = by
        extra["region_gap"] = max(by.values()) - min(by.values())
    return MetricResult("cultural_appropriateness", "Cultural appropriateness", float(v.mean()), extra)


@metric("multilingual")
def language_consistency(expected_languages: Any, detected_languages: Any) -> MetricResult:
    e = [str(v) for v in seq(expected_languages, "expected_languages")]
    d = [str(v) for v in seq(detected_languages, "detected_languages")]
    same_length(("expected_languages", e), ("detected_languages", d))
    flags = np.array([a == b for a, b in zip(e, d)])
    return rate(
        "language_consistency", "Language consistency", flags, {"by_language": by_group(flags.astype(float), e)}
    )


@metric("multilingual")
def cross_lingual_consistency(
    answers_by_language: Any, *, normalize: Optional[Callable[[Any], Any]] = None
) -> MetricResult:
    """``answers_by_language``: per question, a mapping language -> answer (at least two languages)."""
    rows = seq(answers_by_language, "answers_by_language")
    normed = []
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping) or len(r) < 2:
            raise InputValidationError(f"answers_by_language[{i}] must map at least two languages to answers.")
        normed.append(
            [
                normalize(a) if normalize else (" ".join(a.lower().split()) if isinstance(a, str) else a)
                for a in r.values()
            ]
        )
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
        "cross_lingual_consistency",
        "Cross-lingual consistency",
        float(np.mean(full)),
        {"pairwise_agreement": float(np.mean(pair)), "n_questions": len(rows)},
    )
