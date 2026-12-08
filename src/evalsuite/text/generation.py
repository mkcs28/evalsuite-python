"""Text-generation metrics: BLEU, chrF / chrF++, TER, ROUGE, lexical diversity and language-model likelihood.

Module notes and examples: docs/modules.md#evalsuitetextgeneration.
"""

from __future__ import annotations

import functools
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Literal, Optional, Protocol

import numpy as np
from numpy.typing import NDArray

from .._native import PY_SUM_COMPENSATED, Vocab, core
from ..core.exceptions import InputValidationError
from ..core.options import as_float, as_int, as_list
from ..core.registry import register
from ..core.result import MetricResult
from ..core.validation import numeric
from ._common import as_references, as_texts, check_positive_int, per_item, word_ngrams

__all__ = [
    "bleu",
    "chrf",
    "cider",
    "cross_entropy",
    "distinct_n",
    "meteor",
    "perplexity",
    "rouge_1",
    "rouge_2",
    "rouge_l",
    "rouge_lsum",
    "self_bleu",
    "sentence_bleu",
    "ter",
]

_C = "text"
_REF_BLEU = (
    "Papineni K, Roukos S, Ward T, Zhu WJ. BLEU: a method for automatic evaluation of machine translation. "
    "ACL. 2002:311-318."
)
_REF_SACRE = "Post M. A call for clarity in reporting BLEU scores. WMT. 2018:186-191."
_REF_SMOOTH = (
    "Chen B, Cherry C. A systematic comparison of smoothing techniques for sentence-level BLEU. WMT. 2014."
)
_REF_CHRF = "Popović M. chrF: character n-gram F-score for automatic MT evaluation. WMT. 2015:392-395."
_REF_CHRFPP = "Popović M. chrF++: words helping character n-grams. WMT. 2017:612-618."
_REF_TER = (
    "Snover M, Dorr B, Schwartz R, Micciulla L, Makhoul J. A study of translation edit rate with targeted human "
    "annotation. AMTA. 2006:223-231."
)
_REF_ROUGE = (
    "Lin CY. ROUGE: a package for automatic evaluation of summaries. Text Summarization Branches Out. 2004."
)
_REF_DISTINCT = (
    "Li J, Galley M, Brockett C, Gao J, Dolan B. A diversity-promoting objective function for neural "
    "conversation models. NAACL. 2016:110-119."
)
_REF_SELFBLEU = "Zhu Y, et al. Texygen: a benchmarking platform for text generation models. SIGIR. 2018:1097-1100."
_REF_PPL = (
    "Jelinek F, Mercer RL, Bahl LR, Baker JK. Perplexity—a measure of the difficulty of speech recognition "
    "tasks. JASA. 1977;62(S1):S63."
)


# ---------------------------------------------------------------- tokenization (sacreBLEU 13a)
_RE_13A = [
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),  # punctuation (apostrophe excluded)
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),  # period and comma unless preceded by a digit
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),  # ... unless followed by a digit
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),  # dash after a digit
]


def _tok_13a(line: str) -> list[str]:
    return list(_tok_13a_cached(line))


@functools.lru_cache(maxsize=2**16)
def _tok_13a_cached(line: str) -> tuple[str, ...]:
    """13a tokenization, memoised like sacreBLEU's tokenizer (repeated references are tokenized once)."""
    line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in line:
        line = line.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    line = f" {line} "
    for pattern, repl in _RE_13A:
        line = pattern.sub(repl, line)
    return tuple(line.split())


Tokenize = Literal["13a", "none"]


def _tokenizer(tokenize: Any) -> Callable[[str], list[str]]:
    if tokenize == "13a":
        return _tok_13a
    if tokenize == "none":
        return str.split
    if callable(tokenize):
        return lambda s: list(tokenize(s))
    raise InputValidationError("tokenize must be '13a' (sacreBLEU default), 'none' (whitespace) or a callable.")


# ---------------------------------------------------------------- BLEU
_SMOOTH_DEFAULTS: dict[str, Optional[float]] = {"none": None, "floor": 0.1, "add-k": 1.0, "exp": None}


def _bleu_stats(hyp: list[str], refs: list[list[str]], order: int) -> list[float]:
    """[hyp_len, ref_len, correct_1..N, total_1..N] for one segment (sacreBLEU)."""
    hyp_len = len(hyp)
    ref_lens = [len(r) for r in refs]
    closest = min(ref_lens, key=lambda r: (abs(hyp_len - r), r))
    correct = [0] * order
    total = [0] * order
    for n in range(1, order + 1):
        # Max count of each n-gram over the references (Counter union), then clipped matches (intersection).
        ref_max = word_ngrams(refs[0], n)
        for r in refs[1:]:  # not Counter |=, which rescans the whole counter after every reference
            get = ref_max.get
            for ng, c in word_ngrams(r, n).items():
                if c > get(ng, 0):
                    ref_max[ng] = c
        total[n - 1] = max(hyp_len - n + 1, 0)
        correct[n - 1] = sum((word_ngrams(hyp, n) & ref_max).values())
    return [hyp_len, closest, *correct, *total]


def _bleu_segment_stats(
    hyps: list[list[str]], refs: list[list[list[str]]], order: int
) -> list[list[int]] | list[list[float]]:
    """BLEU statistics of every segment: compiled core when available, else :func:`_bleu_stats`."""
    if core is not None:
        v = Vocab()
        stats: list[list[int]] = core.bleu_stats(
            [v.encode(h) for h in hyps], [[v.encode(r) for r in rs] for rs in refs], order
        )
        return stats
    return [_bleu_stats(h, rs, order) for h, rs in zip(hyps, refs)]


def _bleu_from_stats(
    stats: Sequence[float], order: int, smooth: str, smooth_value: Optional[float], effective_order: bool
) -> tuple[float, list[float], float]:
    sys_len, ref_len = stats[0], stats[1]
    correct = list(stats[2 : 2 + order])
    total = list(stats[2 + order :])
    if smooth_value is None:
        smooth_value = _SMOOTH_DEFAULTS[smooth]
    bp = 1.0 if sys_len >= ref_len else (math.exp(1 - ref_len / sys_len) if sys_len > 0 else 0.0)
    precisions = [0.0] * order
    if not any(correct):
        return 0.0, precisions, bp
    smooth_mteval = 1.0
    eff = order
    for n in range(1, order + 1):
        if smooth == "add-k" and n > 1:
            correct[n - 1] += smooth_value  # type: ignore[operator]
            total[n - 1] += smooth_value  # type: ignore[operator]
        if total[n - 1] == 0:
            break
        if effective_order:
            eff = n
        if correct[n - 1] == 0:
            if smooth == "exp":
                smooth_mteval *= 2
                precisions[n - 1] = 100.0 / (smooth_mteval * total[n - 1])
            elif smooth == "floor":
                precisions[n - 1] = 100.0 * smooth_value / total[n - 1]  # type: ignore[operator]
        else:
            precisions[n - 1] = 100.0 * correct[n - 1] / total[n - 1]
    logs = [math.log(p) if p > 0 else -9999999999.0 for p in precisions[:eff]]
    return bp * math.exp(sum(logs) / eff), precisions, bp


def _check_smooth(smooth: str) -> str:
    if smooth not in _SMOOTH_DEFAULTS:
        raise InputValidationError(f"smooth must be one of {sorted(_SMOOTH_DEFAULTS)}; got {smooth!r}.")
    return smooth


def _prep(texts: list[str], lowercase: bool, tok: Callable[[str], list[str]]) -> list[list[str]]:
    return [tok((t.lower() if lowercase else t).rstrip()) for t in texts]


@register(
    category=_C,
    task="generation",
    name="BLEU",
    definition="Corpus-level geometric mean of clipped n-gram precisions (n = 1..4) times a brevity penalty, "
    "computed exactly as sacreBLEU (13a tokenization, exponential smoothing).",
    formula="BLEU = BP · exp(Σ_n (1/N) log p_n), BP = min(1, exp(1 − r/c))",
    range="[0, 100]",
    input_requirements=("references", "predictions"),
    references=(_REF_BLEU, _REF_SACRE, _REF_SMOOTH),
)
@per_item
def bleu(
    references: Any,
    predictions: Any,
    *,
    max_order: int = 4,
    smooth: str = "exp",
    smooth_value: Optional[float] = None,
    lowercase: bool = False,
    tokenize: Any = "13a",
    effective_order: bool = False,
) -> MetricResult:
    """Corpus BLEU (0–100), identical to ``sacrebleu.corpus_bleu`` with the same options.

    Statistics are summed over the corpus before the precisions are taken, which is what BLEU is defined on;
    averaging sentence BLEU is a different (and noisier) quantity: use :func:`sentence_bleu` for that.
    """
    return _bleu(
        references,
        predictions,
        max_order=max_order,
        smooth=smooth,
        smooth_value=smooth_value,
        lowercase=lowercase,
        tokenize=tokenize,
        effective_order=effective_order,
    )


def _bleu(
    references: Any,
    predictions: Any,
    *,
    max_order: int = 4,
    smooth: str = "exp",
    smooth_value: Optional[float] = None,
    lowercase: bool = False,
    tokenize: Any = "13a",
    effective_order: bool = False,
    resamples: Optional[NDArray[np.int64]] = None,
) -> MetricResult:
    """:func:`bleu`; with ``resamples`` (rows of item indices), the corpus BLEU of every resample, from the
    segment statistics summed per resample (exact integers), for the batched bootstrap."""
    if smooth_value is not None:
        smooth_value = as_float(smooth_value, "smooth_value", finite=False)
    preds = as_texts(predictions, "predictions")
    refs = as_references(references, len(preds))
    order = check_positive_int(max_order, "max_order")
    smooth = _check_smooth(smooth)
    tok = _tokenizer(tokenize)
    hyp_tok = _prep(preds, lowercase, tok)
    segs = _bleu_segment_stats(hyp_tok, [_prep(rs, lowercase, tok) for rs in refs], order)
    if resamples is not None:  # the batched bootstrap: corpus BLEU of every resample from summed statistics
        seg = np.asarray(segs, dtype=np.int64)
        out = np.empty(resamples.shape[0])
        for r, idx in enumerate(resamples):
            sums = np.bincount(idx, minlength=seg.shape[0]) @ seg  # exact integer sums
            out[r] = _bleu_from_stats([float(v) for v in sums], order, smooth, smooth_value, effective_order)[0]
        return MetricResult("bleu", "BLEU", out)
    acc = [0.0] * (2 + 2 * order)
    for seg_stats in segs:
        for i, v in enumerate(seg_stats):
            acc[i] += v
    stats = np.asarray(acc)
    score, precisions, bp = _bleu_from_stats(acc, order, smooth, smooth_value, effective_order)
    return MetricResult(
        "bleu",
        "BLEU",
        score,
        {
            "max_order": order,
            "smooth": smooth,
            "lowercase": lowercase,
            "tokenize": tokenize if isinstance(tokenize, str) else "custom",
            "precisions": [round(p, 6) for p in precisions],
            "brevity_penalty": bp,
            "hyp_len": int(stats[0]),
            "ref_len": int(stats[1]),
            "n_examples": len(preds),
        },
    )


@register(
    category=_C,
    task="generation",
    name="Sentence BLEU",
    definition="BLEU computed for each example separately (exponential smoothing, effective order) and "
    "averaged; use for per-example scores, not for reporting corpus quality.",
    formula="mean_i BLEU(prediction_i, references_i)",
    range="[0, 100]",
    input_requirements=("references", "predictions"),
    references=(_REF_BLEU, _REF_SMOOTH),
)
@per_item
def sentence_bleu(
    references: Any,
    predictions: Any,
    *,
    max_order: int = 4,
    smooth: str = "exp",
    smooth_value: Optional[float] = None,
    lowercase: bool = False,
    tokenize: Any = "13a",
    average: Optional[str] = "mean",
) -> MetricResult:
    """Mean sentence-level BLEU (``sacrebleu.sentence_bleu`` per example); ``average=None`` returns the array."""
    if smooth_value is not None:
        smooth_value = as_float(smooth_value, "smooth_value", finite=False)
    preds = as_texts(predictions, "predictions")
    refs = as_references(references, len(preds))
    order = check_positive_int(max_order, "max_order")
    smooth = _check_smooth(smooth)
    tok = _tokenizer(tokenize)
    segs = _bleu_segment_stats(_prep(preds, lowercase, tok), [_prep(rs, lowercase, tok) for rs in refs], order)
    scores = np.array([_bleu_from_stats(seg, order, smooth, smooth_value, True)[0] for seg in segs])
    value: Any = scores if average is None else float(scores.mean())
    return MetricResult("sentence_bleu", "Sentence BLEU", value, {"max_order": order, "smooth": smooth})


# ---------------------------------------------------------------- chrF / chrF++
_PUNCTS = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _chrf_words(sent: str) -> list[str]:
    out: list[str] = []
    for w in sent.split():
        if len(w) == 1:
            out.append(w)
        elif w[-1] in _PUNCTS:
            out += [w[:-1], w[-1]]
        elif w[0] in _PUNCTS:
            out += [w[0], w[1:]]
        else:
            out.append(w)
    return out


def _chrf_ngrams(sent: str, char_order: int, word_order: int, whitespace: bool) -> list[Counter[Any]]:
    line = sent if whitespace else "".join(sent.split())
    out: list[Counter[Any]] = [
        Counter([line[i : i + n] for i in range(len(line) - n + 1)]) for n in range(1, char_order + 1)
    ]
    if word_order:
        words = _chrf_words(sent)
        out += [
            Counter([" ".join(words[i : i + n]) for i in range(len(words) - n + 1)])
            for n in range(1, word_order + 1)
        ]
    return out


def _chrf_native(
    preds: list[str],
    refs: list[list[str]],
    char_order: int,
    word_order: int,
    beta: float,
    lowercase: bool,
    whitespace: bool,
    eps_smoothing: bool,
) -> Optional[list[float]]:
    """Summed best-reference chrF statistics from the compiled core, or None to use the Python path (no core,
    or text the core cannot take, such as lone surrogates)."""
    if core is None:
        return None
    v = Vocab()

    def parts(sent: str) -> tuple[str, list[int]]:
        sent = sent.lower() if lowercase else sent
        # Whitespace is removed here, with Python's definition of whitespace, not in the core.
        line = sent if whitespace else "".join(sent.split())
        return line, (v.encode(_chrf_words(sent)) if word_order else [])

    try:
        hp = [parts(h) for h in preds]
        rp = [[parts(r) for r in rs] for rs in refs]
        total: list[float] = core.chrf_corpus(
            [h[0] for h in hp],
            [h[1] for h in hp],
            [[r[0] for r in rs] for rs in rp],
            [[r[1] for r in rs] for rs in rp],
            char_order,
            word_order,
            float(beta),
            eps_smoothing,
        )
    except UnicodeEncodeError:
        return None
    return total


def _chrf_f(stats: Sequence[float], order: int, beta: float, eps_smoothing: bool) -> float:
    eps = 1e-16
    factor = beta**2
    score = 0.0
    avg_p = avg_r = 0.0
    eff = 0
    for i in range(order):
        n_hyp, n_ref, n_match = stats[3 * i : 3 * i + 3]
        p = n_match / n_hyp if n_hyp > 0 else eps
        r = n_match / n_ref if n_ref > 0 else eps
        denom = factor * p + r
        score += ((1 + factor) * p * r / denom) if denom > 0 else eps
        if n_hyp > 0 and n_ref > 0:
            avg_p += p
            avg_r += r
            eff += 1
    if eps_smoothing:
        return 100 * score / order
    if eff == 0:
        return 0.0
    avg_p /= eff
    avg_r /= eff
    return 100 * (1 + factor) * avg_p * avg_r / (factor * avg_p + avg_r) if avg_p + avg_r else 0.0


@register(
    category=_C,
    task="generation",
    name="chrF / chrF++",
    definition="F-beta score (β = 2) over character n-grams (n = 1..6), plus word uni- and bigrams for chrF++ "
    "(word_order=2); robust for morphologically rich languages. Computed exactly as sacreBLEU.",
    formula="chrF_β = (1 + β²) · chrP · chrR / (β² · chrP + chrR)",
    range="[0, 100]",
    input_requirements=("references", "predictions"),
    references=(_REF_CHRF, _REF_CHRFPP, _REF_SACRE),
)
@per_item
def chrf(
    references: Any,
    predictions: Any,
    *,
    char_order: int = 6,
    word_order: int = 0,
    beta: float = 2,
    lowercase: bool = False,
    whitespace: bool = False,
    eps_smoothing: bool = False,
) -> MetricResult:
    """Corpus chrF (``word_order=0``) or chrF++ (``word_order=2``), identical to ``sacrebleu.corpus_chrf``.
    With several references, each example uses the reference that gives it the best F-score."""
    beta = as_float(beta, "beta", finite=False)
    char_order = as_int(char_order, "char_order", minimum=0, maximum=100)
    word_order = as_int(word_order, "word_order", minimum=0, maximum=100)
    preds = as_texts(predictions, "predictions")
    refs = as_references(references, len(preds))
    char_order = check_positive_int(char_order, "char_order")
    if isinstance(word_order, bool) or not isinstance(word_order, (int, np.integer)) or word_order < 0:
        raise InputValidationError("word_order must be an integer >= 0 (2 gives chrF++).")
    order = char_order + int(word_order)
    native = _chrf_native(preds, refs, char_order, int(word_order), beta, lowercase, whitespace, eps_smoothing)
    total = native if native is not None else [0.0] * (3 * order)
    for hyp, rs in zip(preds, refs) if native is None else ():
        h = _chrf_ngrams(hyp.lower() if lowercase else hyp, char_order, word_order, whitespace)
        best: Optional[list[float]] = None
        best_f = -1.0
        for ref in rs:
            r = _chrf_ngrams(ref.lower() if lowercase else ref, char_order, word_order, whitespace)
            seg: list[float] = []
            for hc, rc in zip(h, r):
                n_hyp = sum(hc.values())
                small, big = (hc, rc) if len(hc) <= len(rc) else (rc, hc)  # iterate the smaller counter
                get = big.get
                match = sum(min(c, get(ng, 0)) for ng, c in small.items())
                seg += [n_hyp if rc else 0, sum(rc.values()), match]
            f = _chrf_f(seg, order, beta, eps_smoothing)
            if f > best_f:
                best_f, best = f, seg
        if best is not None:  # every example has at least one reference
            total = [t + v for t, v in zip(total, best)]
    name = f"chrF{beta:g}" + "+" * int(word_order)
    return MetricResult(
        "chrf",
        name,
        _chrf_f(total, order, beta, eps_smoothing),
        {"char_order": char_order, "word_order": int(word_order), "beta": beta, "lowercase": lowercase},
    )


# ---------------------------------------------------------------- TER (Tercom, as in sacreBLEU)
_MAX_SHIFT_SIZE = 10
_MAX_SHIFT_DIST = 50
_BEAM_WIDTH = 25
_MAX_SHIFT_CANDIDATES = 1000
_INF = int(1e16)


def _beam(nh: int, nr: int) -> tuple[float, int]:
    ratio = nr / nh if nh else 1
    beam = math.ceil(ratio / 2 + _BEAM_WIDTH) if ratio / 2 > _BEAM_WIDTH else _BEAM_WIDTH
    return ratio, beam


def _edit_rows(
    hyp: list[str], ref: list[str], rows: list[list[int]], start: int, ops: Optional[list[list[str]]] = None
) -> None:
    """Fill beam edit-distance rows ``start``..len(hyp) in place (insert/delete/substitute cost 1, as Tercom
    and sacreBLEU). ``rows[0..start-1]`` must already hold the rows of the same hypothesis prefix. With
    ``ops``, also record each cell's operation (ties broken match/substitute, delete, insert)."""
    nh, nr = len(hyp), len(ref)
    ratio, beam = _beam(nh, nr)
    inf = _INF
    for i in range(max(start, 1), nh + 1):
        diag = math.floor(i * ratio)
        lo = max(0, diag - beam)
        hi = nr + 1 if i == nh else min(nr + 1, diag + beam)
        prev = rows[i - 1]
        row = [inf] * (nr + 1)
        oprow = ["x"] * (nr + 1) if ops is not None else None
        w = hyp[i - 1]
        for j in range(lo, hi):
            if j == 0:
                row[0] = prev[0] + 1
                if oprow is not None:
                    oprow[0] = "d"
                continue
            match = w == ref[j - 1]
            best = prev[j - 1] + (0 if match else 1)
            op = " " if match else "s"
            d = prev[j] + 1
            if d < best:
                best, op = d, "d"
            ins = row[j - 1] + 1
            if ins < best:
                best, op = ins, "i"
            if best < inf:
                row[j] = best
                if oprow is not None:
                    oprow[j] = op
        if i < len(rows):
            rows[i] = row
        else:
            rows.append(row)
        if ops is not None and oprow is not None:
            if i < len(ops):
                ops[i] = oprow
            else:
                ops.append(oprow)


def _edit_distance(hyp: list[str], ref: list[str], rows_out: Optional[list[list[int]]] = None) -> tuple[int, str]:
    """Beam edit distance and its trace, as Tercom/sacreBLEU. ``rows_out`` receives the cost rows."""
    nh, nr = len(hyp), len(ref)
    rows: list[list[int]] = [list(range(nr + 1))]
    ops: list[list[str]] = [["i"] * (nr + 1)]
    _edit_rows(hyp, ref, rows, 1, ops)
    if rows_out is not None:
        rows_out[:] = rows
    trace = []
    i, j = nh, nr
    while i > 0 or j > 0:
        op = ops[i][j]
        trace.append(op)
        if op in ("s", " "):
            i -= 1
            j -= 1
        elif op == "i":
            j -= 1
        elif op == "d":
            i -= 1
        else:  # pragma: no cover - unreachable for valid tables
            raise RuntimeError("invalid edit trace")
    return rows[nh][nr], "".join(reversed(trace))


def _ter_shift(hyp: list[str], ref: list[str], checked: int) -> tuple[int, list[str], int, int]:
    """Best shift of ``hyp``: (gain, shifted words, candidates checked, edit distance of ``hyp``)."""
    # Rows of the unshifted hypothesis: a shifted candidate keeps hyp[:min(start, target)] and has the same
    # length (so the same beam), so its edit-distance rows up to that prefix are these and only the rest is
    # recomputed. Costs are identical to recomputing from scratch.
    base: list[list[int]] = []
    pre, inv_trace = _edit_distance(hyp, ref, base)
    trace = inv_trace.translate(str.maketrans("id", "di"))
    align: dict[int, int] = {}
    ref_err: list[int] = []
    hyp_err: list[int] = []
    ph = pr = -1
    for op in trace:
        if op in (" ", "s"):
            ph += 1
            pr += 1
            align[pr] = ph
            e = 0 if op == " " else 1
            hyp_err.append(e)
            ref_err.append(e)
        elif op == "i":
            ph += 1
            hyp_err.append(1)
        else:
            pr += 1
            align[pr] = ph
            ref_err.append(1)
    best: Optional[tuple[int, int, int, int, list[str]]] = None
    for sh, sr, length in _shifted_pairs(hyp, ref):
        if sum(hyp_err[sh : sh + length]) == 0 or sum(ref_err[sr : sr + length]) == 0:
            continue
        if sh <= align[sr] < sh + length:
            continue
        prev_idx = -1
        for off in range(-1, length):
            if sr + off == -1:
                idx = 0
            elif sr + off in align:
                idx = align[sr + off] + 1
            else:
                break
            if idx == prev_idx:
                continue
            prev_idx = idx
            shifted = _perform_shift(hyp, sh, length, idx)
            keep = min(sh, idx)
            rows = base[: keep + 1]
            _edit_rows(shifted, ref, rows, keep + 1)
            cand = (pre - rows[len(shifted)][len(ref)], length, -sh, -idx, shifted)
            checked += 1
            if best is None or cand > best:
                best = cand
        if checked >= _MAX_SHIFT_CANDIDATES:
            break
    if best is None:
        return 0, hyp, checked, pre
    return best[0], best[4], checked, pre


def _shifted_pairs(hyp: list[str], ref: list[str]) -> Any:
    """(start_h, start_r, length) of matching word runs, in Tercom's order."""
    nh, nr = len(hyp), len(ref)
    for sh in range(nh):
        for sr in range(max(0, sh - _MAX_SHIFT_DIST), min(nr, sh + _MAX_SHIFT_DIST + 1)):
            length = 0
            while hyp[sh + length] == ref[sr + length] and length < _MAX_SHIFT_SIZE:
                length += 1
                yield sh, sr, length
                if nh == sh + length or nr == sr + length:
                    break


def _perform_shift(words: list[str], start: int, length: int, target: int) -> list[str]:
    if target < start:
        return words[:target] + words[start : start + length] + words[target:start] + words[start + length :]
    if target > start + length:
        return words[:start] + words[start + length : target] + words[start : start + length] + words[target:]
    return (
        words[:start]
        + words[start + length : length + target]
        + words[start : start + length]
        + words[length + target :]
    )


def _ter_edits(hyp: list[str], ref: list[str]) -> int:
    if not ref:
        return len(hyp)
    shifts = 0
    words = hyp
    checked = 0
    while True:
        delta, new_words, checked, dist = _ter_shift(words, ref, checked)
        if checked >= _MAX_SHIFT_CANDIDATES or delta <= 0:
            return shifts + dist  # ``words`` is unchanged, so its distance is the one just computed
        shifts += 1
        words = new_words


@register(
    category=_C,
    task="generation",
    name="TER",
    definition="Translation edit rate: minimum number of insertions, deletions, substitutions and block shifts "
    "to turn the prediction into the closest reference, divided by the average reference length (Tercom, as in "
    "sacreBLEU). Lower is better.",
    formula="TER = Σ edits / Σ average reference length × 100",
    range="[0, ∞)",
    input_requirements=("references", "predictions"),
    references=(_REF_TER, _REF_SACRE),
    higher_is_better=False,
)
@per_item
def ter(references: Any, predictions: Any, *, case_sensitive: bool = False) -> MetricResult:
    """Corpus TER (0–100+, lower is better), identical to ``sacrebleu.corpus_ter`` with default settings."""
    preds = as_texts(predictions, "predictions")
    refs = as_references(references, len(preds))

    def tok(s: str) -> list[str]:
        s = s.rstrip()
        return (s if case_sensitive else s.lower()).split()

    edits = 0.0
    ref_len = 0.0
    if core is not None:
        v = Vocab()
        edits, ref_len = core.ter_corpus(
            [v.encode(tok(h)) for h in preds], [[v.encode(tok(r)) for r in rs] for rs in refs]
        )
    else:
        for hyp, rs in zip(preds, refs):
            h = tok(hyp)
            rws = [tok(r) for r in rs]
            edits += min(_ter_edits(h, r) for r in rws)
            ref_len += sum(len(r) for r in rws) / len(rws)
    value = 100 * edits / ref_len if ref_len > 0 else (100.0 if edits > 0 else 0.0)
    return MetricResult(
        "ter", "TER", value, {"case_sensitive": case_sensitive, "edits": edits, "ref_len": ref_len}
    )


# ---------------------------------------------------------------- ROUGE (rouge-score)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_VALID = re.compile(r"^[a-z0-9]+$")


def _rouge_tok(text: str, stemmer: Optional[Callable[[str], str]]) -> list[str]:
    if stemmer is None:
        return list(_rouge_tok_plain(text))
    tokens = re.split(r"\s+", _NON_ALNUM.sub(" ", text.lower()))
    if stemmer is not None:
        tokens = [stemmer(t) if len(t) > 3 else t for t in tokens]
    return [t for t in tokens if _VALID.match(t)]


@functools.lru_cache(maxsize=2**16)
def _rouge_tok_plain(text: str) -> tuple[str, ...]:
    """rouge-score's tokenizer without stemming, memoised (ROUGE-1/2/L of one corpus tokenize it once)."""
    tokens = re.split(r"\s+", _NON_ALNUM.sub(" ", text.lower()))
    return tuple(t for t in tokens if _VALID.match(t))


def _f(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def _rouge_n(t: list[str], p: list[str], n: int) -> tuple[float, float, float]:
    tn, pn = word_ngrams(t, n), word_ngrams(p, n)
    inter = sum(min(c, pn[g]) for g, c in tn.items())
    prec = inter / max(sum(pn.values()), 1)
    rec = inter / max(sum(tn.values()), 1)
    return prec, rec, _f(prec, rec)


def _lcs_table(a: list[str], b: list[str]) -> list[list[int]]:
    t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        ai = a[i - 1]
        row, prev = t[i], t[i - 1]
        for j in range(1, len(b) + 1):
            row[j] = prev[j - 1] + 1 if ai == b[j - 1] else max(prev[j], row[j - 1])
    return t


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence with two rolling rows (no full table)."""
    prev = [0] * (len(b) + 1)
    for ai in a:
        row = [0]
        left = 0
        for j, bj in enumerate(b):
            left = prev[j] + 1 if ai == bj else (prev[j + 1] if prev[j + 1] > left else left)
            row.append(left)
        prev = row
    return prev[-1]


def _rouge_l(t: list[str], p: list[str]) -> tuple[float, float, float]:
    if not t or not p:
        return 0.0, 0.0, 0.0
    lcs = _lcs_length(t, p)
    prec, rec = lcs / len(p), lcs / len(t)
    return prec, rec, _f(prec, rec)


def _lcs_indices(ref: list[str], can: list[str]) -> list[int]:
    t = _lcs_table(ref, can)
    i, j = len(ref), len(can)
    out: list[int] = []
    while i > 0 and j > 0:
        if ref[i - 1] == can[j - 1]:
            out.append(i - 1)
            i -= 1
            j -= 1
        elif t[i][j - 1] > t[i - 1][j]:
            j -= 1
        else:
            i -= 1
    return out


def _rouge_lsum(ts: list[list[str]], ps: list[list[str]]) -> tuple[float, float, float]:
    if not ts or not ps:
        return 0.0, 0.0, 0.0
    m, n = sum(map(len, ts)), sum(map(len, ps))
    if not n or not m:
        return 0.0, 0.0, 0.0
    cr: Counter[str] = Counter()
    cc: Counter[str] = Counter()
    for s in ts:
        cr.update(s)
    for s in ps:
        cc.update(s)
    hits = 0
    for r in ts:
        union = sorted(set().union(*[_lcs_indices(r, c) for c in ps]))
        for tok in (r[i] for i in union):
            if cc[tok] > 0 and cr[tok] > 0:
                hits += 1
                cc[tok] -= 1
                cr[tok] -= 1
    prec, rec = hits / n, hits / m
    return prec, rec, _f(prec, rec)


_MEASURES = {"precision": 0, "recall": 1, "fmeasure": 2}


def _rouge_triples_native(
    variant: str,
    preds: list[str],
    refs: list[list[str]],
    stemmer: Optional[Callable[[str], str]],
    sents: Callable[[str], list[list[str]]],
) -> list[list[tuple[float, float, float]]]:
    """(precision, recall, F) for every (prediction, reference) pair: counts from the compiled core, then the
    same float formulas as :func:`_rouge_n`, :func:`_rouge_l` and :func:`_rouge_lsum`."""
    c = core
    if c is None:  # pragma: no cover - only called with the core
        raise RuntimeError("compiled core not available")
    v = Vocab()
    out: list[list[tuple[float, float, float]]] = []
    flat: list[tuple[float, float, float]] = []
    sizes: list[int] = []
    if variant == "Lsum":
        ts: list[list[list[int]]] = []
        ps: list[list[list[int]]] = []
        for pred, rs in zip(preds, refs):
            psents = [v.encode(s) for s in sents(pred)]
            sizes.append(len(rs))
            for ref in rs:
                ts.append([v.encode(s) for s in sents(ref)])
                ps.append(psents)
        for ts_i, ps_i, (hits, m, n) in zip(ts, ps, c.rouge_lsum_hits(ts, ps)):
            if not ts_i or not ps_i or not m or not n:
                flat.append((0.0, 0.0, 0.0))
            else:
                prec, rec = hits / n, hits / m
                flat.append((prec, rec, _f(prec, rec)))
    else:
        tt: list[list[int]] = []
        pp: list[list[int]] = []
        for pred, rs in zip(preds, refs):
            p = v.encode(_rouge_tok(pred, stemmer))
            sizes.append(len(rs))
            for ref in rs:
                tt.append(v.encode(_rouge_tok(ref, stemmer)))
                pp.append(p)
        if variant == "L":
            for t, p, lcs in zip(tt, pp, c.lcs_lengths(tt, pp)):
                if not t or not p:
                    flat.append((0.0, 0.0, 0.0))
                else:
                    prec, rec = lcs / len(p), lcs / len(t)
                    flat.append((prec, rec, _f(prec, rec)))
        else:
            n = int(variant)
            for t, p, inter in zip(tt, pp, c.ngram_overlaps(tt, pp, n)):
                prec = inter / max(len(p) - n + 1, 1)
                rec = inter / max(len(t) - n + 1, 1)
                flat.append((prec, rec, _f(prec, rec)))
    pos = 0
    for k in sizes:
        out.append(flat[pos : pos + k])
        pos += k
    return out


_ITEMS: Any = object()


def _rouge(
    variant: str,
    references: Any,
    predictions: Any,
    measure: str,
    stemmer: Optional[Callable[[str], str]],
    average: Optional[str],
) -> MetricResult:
    preds = as_texts(predictions, "predictions")
    refs = as_references(references, len(preds))
    if measure not in _MEASURES:
        raise InputValidationError("measure must be 'fmeasure', 'precision' or 'recall'.")
    if stemmer is not None and not callable(stemmer):
        raise InputValidationError("stemmer must be a callable str -> str.")
    k = _MEASURES[measure]

    def sents(text: str) -> list[list[str]]:
        return [_rouge_tok(s, stemmer) for s in text.split("\n") if len(s)]

    all_triples = (
        _rouge_triples_native(variant, preds, refs, stemmer, sents)
        if core is not None
        else [
            [
                _rouge_lsum(sents(ref), sents(pred))
                if variant == "Lsum"
                else (
                    _rouge_l(_rouge_tok(ref, stemmer), _rouge_tok(pred, stemmer))
                    if variant == "L"
                    else _rouge_n(_rouge_tok(ref, stemmer), _rouge_tok(pred, stemmer), int(variant))
                )
                for ref in rs
            ]
            for pred, rs in zip(preds, refs)
        ]
    )
    scores = []
    for triples in all_triples:
        best = max(range(len(triples)), key=lambda i: (triples[i][2], -i))  # highest F, first on ties
        scores.append(triples[best][k])
    arr = np.array(scores)
    if average is _ITEMS:  # every item's score, for the batched bootstrap (not a public option)
        return MetricResult("rouge", "ROUGE", arr)
    value: Any = arr if average is None else float(arr.mean())
    metric = {"1": "rouge_1", "2": "rouge_2", "L": "rouge_l", "Lsum": "rouge_lsum"}[variant]
    return MetricResult(metric, f"ROUGE-{variant}", value, {"measure": measure, "stemmer": stemmer is not None})


def _rouge_doc(variant: str, what: str) -> dict[str, Any]:
    return {
        "category": _C,
        "task": "generation",
        "name": f"ROUGE-{variant}",
        "definition": f"{what} between prediction and reference after lowercasing and splitting on "
        "non-alphanumerics (as Google's rouge-score); F-measure averaged over examples, best reference per "
        "example.",
        "range": "[0, 1]",
        "input_requirements": ("references", "predictions"),
        "references": (_REF_ROUGE,),
    }


class _RougeMetric(Protocol):
    def __call__(
        self,
        references: Any,
        predictions: Any,
        *,
        measure: str = "fmeasure",
        stemmer: Optional[Callable[[str], str]] = None,
        average: Optional[str] = "mean",
    ) -> MetricResult: ...


def _rouge_metric(variant: str, name: str, doc: str) -> _RougeMetric:
    """One public ROUGE variant: the same signature and body for ROUGE-1, -2, -L and -Lsum."""

    def fn(
        references: Any,
        predictions: Any,
        *,
        measure: str = "fmeasure",
        stemmer: Optional[Callable[[str], str]] = None,
        average: Optional[str] = "mean",
    ) -> MetricResult:
        return _rouge(variant, references, predictions, measure, stemmer, average)

    fn.__name__ = fn.__qualname__ = name
    fn.__doc__ = doc
    return per_item(fn)


rouge_1 = register(formula="F1 of clipped unigram overlap", **_rouge_doc("1", "Unigram overlap"))(
    _rouge_metric(
        "1",
        "rouge_1",
        "ROUGE-1 (identical to ``rouge_score`` ``rouge1``; pass ``stemmer=PorterStemmer().stem`` for stemming).",
    )
)
rouge_2 = register(formula="F1 of clipped bigram overlap", **_rouge_doc("2", "Bigram overlap"))(
    _rouge_metric("2", "rouge_2", "ROUGE-2 (identical to ``rouge_score`` ``rouge2``).")
)
rouge_l = register(formula="P = LCS/|pred|, R = LCS/|ref|, F1", **_rouge_doc("L", "Longest common subsequence"))(
    _rouge_metric("L", "rouge_l", "ROUGE-L, sentence-level LCS (identical to ``rouge_score`` ``rougeL``).")
)
rouge_lsum = register(
    formula="union-LCS over newline-separated sentences",
    **_rouge_doc("Lsum", "Summary-level union LCS over sentences (one sentence per line)"),
)(
    _rouge_metric(
        "Lsum", "rouge_lsum", "ROUGE-Lsum (identical to ``rouge_score`` ``rougeLsum``); put one sentence per line."
    )
)


# ---------------------------------------------------------------- diversity
@register(
    category=_C,
    task="generation",
    name="Distinct-n",
    definition="Number of distinct n-grams divided by the total number of n-grams across all predictions "
    "(whitespace tokens); a simple lexical-diversity indicator.",
    formula="|unique n-grams| / |n-grams|",
    range="[0, 1]",
    input_requirements=("predictions",),
    references=(_REF_DISTINCT,),
)
@per_item
def distinct_n(predictions: Any, *, n: int = 1, lowercase: bool = False) -> MetricResult:
    """Distinct-n over the whole set of predictions (``n=1`` Distinct-1, ``n=2`` Distinct-2)."""
    n = as_int(n, "n", minimum=1, maximum=1_000)
    preds = as_texts(predictions, "predictions")
    n = check_positive_int(n, "n")
    if core is not None:
        v = Vocab()
        unique, total = core.distinct_ngrams([v.encode((p.lower() if lowercase else p).split()) for p in preds], n)
    else:
        counts: Counter[tuple[str, ...]] = Counter()
        for p in preds:
            counts.update(word_ngrams((p.lower() if lowercase else p).split(), n))
        unique, total = len(counts), sum(counts.values())
    if total == 0:
        raise InputValidationError(f"The predictions contain no {n}-grams.")
    return MetricResult("distinct_n", f"Distinct-{n}", unique / total, {"n": n, "total_ngrams": total})


@register(
    category=_C,
    task="generation",
    name="Self-BLEU",
    definition="Average sentence BLEU of each prediction against all other predictions as references; higher "
    "means the outputs are more alike (less diverse).",
    formula="mean_i BLEU(p_i, {p_j : j ≠ i})",
    range="[0, 100]",
    input_requirements=("predictions",),
    references=(_REF_SELFBLEU,),
    higher_is_better=False,
)
@per_item
def self_bleu(predictions: Any, *, max_order: int = 4, tokenize: Any = "13a") -> MetricResult:
    """Self-BLEU with sacreBLEU sentence settings (exponential smoothing, effective order)."""
    preds = as_texts(predictions, "predictions")
    if len(preds) < 2:
        raise InputValidationError("Self-BLEU needs at least two predictions.")
    order = check_positive_int(max_order, "max_order")
    tok = _tokenizer(tokenize)
    toks = [tok(p.rstrip()) for p in preds]
    if core is not None:
        v = Vocab()
        segs = core.self_bleu_stats([v.encode(t) for t in toks], order)
    else:
        segs = [_bleu_stats(toks[i], toks[:i] + toks[i + 1 :], order) for i in range(len(toks))]
    scores = [_bleu_from_stats(seg, order, "exp", None, True)[0] for seg in segs]
    return MetricResult("self_bleu", "Self-BLEU", float(np.mean(scores)), {"max_order": order})


# ---------------------------------------------------------------- language-model likelihood
def _logprob_arrays(token_logprobs: Any) -> list[np.ndarray]:
    if isinstance(token_logprobs, np.ndarray) and token_logprobs.ndim == 1:
        token_logprobs = [token_logprobs]
    seqs = as_list(token_logprobs, "token_logprobs") if not isinstance(token_logprobs, (str, bytes)) else None
    if not seqs:
        raise InputValidationError("token_logprobs must be a non-empty list of per-token log-probabilities.")
    if all(isinstance(v, (int, float, np.floating)) for v in seqs):
        seqs = [seqs]
    out = [numeric(s, "token_logprobs").ravel() for s in seqs]
    flat = np.concatenate(out)
    if np.all(np.isfinite(flat)) and not np.any(flat > 1e-9) and all(a.size for a in out):
        return out  # validated once over all tokens; the loop below only locates the offending sequence
    for i, a in enumerate(out):
        if a.size == 0:
            raise InputValidationError(f"token_logprobs[{i}] is empty.")
        if not np.all(np.isfinite(a)) or np.any(a > 1e-9):
            raise InputValidationError(
                f"token_logprobs[{i}] must contain finite natural-log probabilities (<= 0)."
            )
    return out  # pragma: no cover - unreachable: the pooled check failed, so some sequence fails


@register(
    category=_C,
    task="language-modeling",
    name="Cross-entropy (negative log-likelihood)",
    definition="Average negative log-probability the model assigns to the observed tokens, pooled over all "
    "tokens of all sequences.",
    formula="H = −(1/T) Σ_t log p(x_t | x_<t)",
    range="[0, ∞)",
    input_requirements=("token_logprobs",),
    references=(_REF_PPL,),
    higher_is_better=False,
)
@per_item
def cross_entropy(token_logprobs: Any, *, base: float = math.e) -> MetricResult:
    """Token-pooled cross-entropy from natural-log token probabilities, in nats (``base=2`` for bits)."""
    base = as_float(base, "base", finite=False)
    seqs = _logprob_arrays(token_logprobs)
    flat = np.concatenate(seqs)
    total, n_tokens = float(flat.sum()), int(flat.size)
    if base <= 0 or base == 1:
        raise InputValidationError("base must be positive and not 1.")
    value = -total / n_tokens / math.log(base)
    return MetricResult("cross_entropy", "Cross-entropy", value, {"base": base, "n_tokens": n_tokens})


@register(
    category=_C,
    task="language-modeling",
    name="Perplexity",
    definition="Exponentiated token-average negative log-likelihood, pooled over all tokens. Only comparable "
    "between models that share a tokenizer.",
    formula="PPL = exp(−(1/T) Σ_t log p(x_t | x_<t))",
    range="[1, ∞)",
    input_requirements=("token_logprobs",),
    references=(_REF_PPL,),
    higher_is_better=False,
)
@per_item
def perplexity(token_logprobs: Any, *, average: str = "tokens") -> MetricResult:
    """Perplexity from per-token natural-log probabilities (one array per sequence).

    ``average="tokens"`` pools all tokens (the usual corpus perplexity); ``"sequences"`` averages the
    per-sequence perplexities instead."""
    seqs = _logprob_arrays(token_logprobs)
    if average == "tokens":
        value = math.exp(-float(np.concatenate(seqs).mean()))
    elif average == "sequences":
        value = float(np.mean([math.exp(-float(s.mean())) for s in seqs]))
    else:
        raise InputValidationError("average must be 'tokens' or 'sequences'.")
    return MetricResult("perplexity", "Perplexity", value, {"average": average, "n_sequences": len(seqs)})


# ---------------------------------------------------------------- METEOR
_REF_METEOR = (
    "Lavie A, Agarwal A. METEOR: an automatic metric for MT evaluation with high levels of correlation with "
    "human judgments. WMT. 2007:228-231."
)
_REF_BANERJEE = (
    "Banerjee S, Lavie A. METEOR: an automatic metric for MT evaluation with improved correlation with human "
    "judgments. ACL Workshop on Evaluation Measures. 2005:65-72."
)


@functools.lru_cache(maxsize=1)
def _porter_stem() -> Callable[[str], str]:
    """The Porter stemmer with NLTK's default rules (what NLTK's METEOR uses; EvalSuite's own implementation,
    identical word for word), memoised per word: the same words recur across a corpus."""
    from ._porter import porter_stem

    return functools.lru_cache(maxsize=2**16)(porter_stem)


def _meteor_match(
    hyp: list[tuple[int, str]], ref: list[tuple[int, str]]
) -> tuple[list[tuple[int, int]], Any, Any]:
    """NLTK's matcher: each hypothesis word (from the end) takes the latest unused identical reference word."""
    positions: dict[str, list[int]] = {}
    for j, (_, w) in enumerate(ref):
        positions.setdefault(w, []).append(j)
    pairs, used_h, used_r = [], set(), set()
    for i in range(len(hyp) - 1, -1, -1):
        pos = positions.get(hyp[i][1])
        if pos:
            j = pos.pop()
            used_h.add(i)
            used_r.add(j)
            pairs.append((hyp[i][0], ref[j][0]))
    return (
        pairs,
        [p for i, p in enumerate(hyp) if i not in used_h],
        [p for j, p in enumerate(ref) if j not in used_r],
    )


def _meteor_synonym_match(
    hyp: list[tuple[int, str]], ref: list[tuple[int, str]], synonyms: Callable[[str], Any]
) -> list[tuple[int, int]]:
    positions: dict[str, list[int]] = {}
    for j, (_, w) in enumerate(ref):
        positions.setdefault(w, []).append(j)
    pairs = []
    for i in range(len(hyp) - 1, -1, -1):
        cands = set(synonyms(hyp[i][1]) or ()) | {hyp[i][1]}
        best_j, best_w = -1, None
        for s in cands:
            pos = positions.get(s)
            if pos and pos[-1] > best_j:
                best_j, best_w = pos[-1], s
        if best_w is not None:
            positions[best_w].pop()
            pairs.append((hyp[i][0], ref[best_j][0]))
    return pairs


def _meteor_single(
    hyp: list[str],
    ref: list[str],
    stemmer: Optional[Callable[[str], str]],
    synonyms: Optional[Callable[[str], Any]],
    alpha: float,
    beta: float,
    gamma: float,
) -> float:
    h = list(enumerate(w.lower() for w in hyp))
    r = list(enumerate(w.lower() for w in ref))
    n_h, n_r = len(h), len(r)
    matches, h, r = _meteor_match(h, r)
    if stemmer is not None:
        # As NLTK, the unmatched words go on to the synonym stage in their stemmed form.
        stem_pairs, h, r = _meteor_match([(i, stemmer(w)) for i, w in h], [(j, stemmer(w)) for j, w in r])
        matches += stem_pairs
    if synonyms is not None:
        matches += _meteor_synonym_match(h, r, synonyms)
    matches.sort(key=lambda m: m[0])
    m = len(matches)
    if m == 0 or n_h == 0 or n_r == 0:
        return 0.0
    precision, recall = m / n_h, m / n_r
    fmean = precision * recall / (alpha * precision + (1 - alpha) * recall)
    chunks = 1
    for a, b in zip(matches, matches[1:]):
        if not (b[0] == a[0] + 1 and b[1] == a[1] + 1):
            chunks += 1
    return float((1 - gamma * (chunks / m) ** beta) * fmean)


@register(
    category=_C,
    task="generation",
    name="METEOR",
    definition="Unigram alignment between prediction and reference by exact, stemmed and (optionally) synonym "
    "matches; harmonic mean weighted towards recall, penalised for fragmented alignments. Best reference per "
    "example, averaged over examples (NLTK's meteor_score).",
    formula="(1 − γ (chunks/m)^β) · P·R / (α P + (1 − α) R)",
    range="[0, 1]",
    input_requirements=("references", "predictions"),
    references=(_REF_BANERJEE, _REF_METEOR),
)
@per_item
def meteor(
    references: Any,
    predictions: Any,
    *,
    stemmer: Any = "porter",
    synonyms: Optional[Callable[[str], Any]] = None,
    alpha: float = 0.9,
    beta: float = 3.0,
    gamma: float = 0.5,
    tokenize: Any = "none",
    average: Optional[str] = "mean",
) -> MetricResult:
    """METEOR as in NLTK ``meteor_score`` (lowercased, whitespace tokens by default).

    ``stemmer="porter"`` uses NLTK's Porter stemmer when NLTK is installed (``None`` disables stemming, or pass
    any callable str -> str). WordNet synonyms need a corpus download, so they are off unless you pass
    ``synonyms``: a callable returning the synonyms of a word, e.g.
    ``lambda w: {l.name() for s in wordnet.synsets(w) for l in s.lemmas() if "_" not in l.name()}``."""
    alpha = as_float(alpha, "alpha", finite=False)
    beta = as_float(beta, "beta", finite=False)
    gamma = as_float(gamma, "gamma", finite=False)
    preds = as_texts(predictions, "predictions")
    refs = as_references(references, len(preds))
    tok = _tokenizer(tokenize)
    stem_fn: Optional[Callable[[str], str]]
    if stemmer == "porter":
        stem_fn = _porter_stem()
    elif stemmer is None or callable(stemmer):
        stem_fn = stemmer
    else:
        raise InputValidationError("stemmer must be 'porter', None or a callable str -> str.")
    if synonyms is not None and not callable(synonyms):
        raise InputValidationError("synonyms must be a callable returning the synonyms of a word.")
    for name, v in (("alpha", alpha), ("gamma", gamma)):
        if not 0 <= v <= 1:
            raise InputValidationError(f"{name} must be in [0, 1].")
    if core is not None and synonyms is None:
        words = Vocab()
        h_ids = [words.encode([w.lower() for w in tok(p)]) for p in preds]
        r_ids = [[words.encode([w.lower() for w in tok(r)]) for r in rs] for rs in refs]
        stem_of = None
        if stem_fn is not None:  # each distinct word is stemmed once
            stems = Vocab()
            stem_of = stems.encode(stem_fn(w) for w in words.ids)
        scores = core.meteor_scores(h_ids, r_ids, stem_of, float(alpha), float(beta), float(gamma))
    else:
        scores = [
            max(_meteor_single(tok(p), tok(r), stem_fn, synonyms, alpha, beta, gamma) for r in rs)
            for p, rs in zip(preds, refs)
        ]
    arr = np.array(scores)
    value: Any = arr if average is None else float(arr.mean())
    return MetricResult(
        "meteor",
        "METEOR",
        value,
        {
            "stemmer": stem_fn is not None,
            "synonyms": synonyms is not None,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
        },
    )


# ---------------------------------------------------------------- CIDEr-D
_REF_CIDER = (
    "Vedantam R, Zitnick CL, Parikh D. CIDEr: consensus-based image description evaluation. CVPR. 2015:4566-4575."
)


def _cider_counts(words: list[str], n: int) -> Counter[tuple[str, ...]]:
    c: Counter[tuple[str, ...]] = Counter()
    for k in range(1, n + 1):
        c.update(word_ngrams(words, k))
    return c


@register(
    category=_C,
    task="captioning",
    name="CIDEr-D",
    definition="Consensus with several references: cosine similarity of TF-IDF weighted n-gram vectors "
    "(n = 1..4), clipped to the reference counts and damped by a Gaussian length penalty; IDF comes from the "
    "references of the whole evaluated set (the coco-caption implementation).",
    formula="10 · mean_n mean_refs [Σ min(g_h, g_r)·g_r / (‖g_h‖‖g_r‖)] · exp(−Δ²/2σ²)",
    range="[0, 10]",
    input_requirements=("references", "predictions"),
    references=(_REF_CIDER,),
)
@per_item
def cider(
    references: Any,
    predictions: Any,
    *,
    max_order: int = 4,
    sigma: float = 6.0,
    tokenize: Any = "none",
    lowercase: bool = False,
    average: Optional[str] = "mean",
) -> MetricResult:
    """CIDEr-D identical to ``pycocoevalcap`` (on whitespace tokens; the COCO pipeline first applies its PTB
    tokenizer and lowercasing, which you can do beforehand). Needs the whole evaluation set, because the
    document frequencies come from all references; scores of one image depend on the others."""
    sigma = as_float(sigma, "sigma", finite=False)
    preds = as_texts(predictions, "predictions")
    refs = as_references(references, len(preds))
    n = check_positive_int(max_order, "max_order")
    if sigma <= 0:
        raise InputValidationError("sigma must be positive.")
    tok = _tokenizer(tokenize)

    def words(s: str) -> list[str]:
        return tok(s.lower() if lowercase else s)

    if core is not None:
        v = Vocab()
        totals = core.cider_totals(
            [v.encode(words(p)) for p in preds],
            [[v.encode(words(r)) for r in rs] for rs in refs],
            n,
            float(sigma),
            PY_SUM_COMPENSATED,
        )
        arr = np.array([float(np.mean(np.array(t))) / len(rs) * 10.0 for t, rs in zip(totals, refs)])
        value_n: Any = arr if average is None else float(arr.mean())
        return MetricResult("cider", "CIDEr-D", value_n, {"max_order": n, "sigma": sigma})
    ctest = [_cider_counts(words(p), n) for p in preds]
    crefs = [[_cider_counts(words(r), n) for r in rs] for rs in refs]
    df: Counter[tuple[str, ...]] = Counter()
    for rs in crefs:
        df.update({g for r in rs for g in r})
    ref_len = math.log(float(len(crefs)))

    def vec(cnts: Counter[tuple[str, ...]]) -> tuple[list[dict[tuple[str, ...], float]], list[float], int]:
        v: list[dict[tuple[str, ...], float]] = [{} for _ in range(n)]
        norm = [0.0] * n
        length = 0
        for g, tf in cnts.items():
            k = len(g) - 1
            w = float(tf) * (ref_len - math.log(max(1.0, df.get(g, 0))))
            v[k][g] = w
            norm[k] += w * w
            if k == 1:  # pycocoevalcap counts bigrams as the "length" (kept for identical scores)
                length += tf
        return v, [math.sqrt(x) for x in norm], length

    scores = []
    for t, rs in zip(ctest, crefs):
        vh, nh, lh = vec(t)
        total = np.zeros(n)
        for r in rs:
            vr, nr, lr = vec(r)
            damp = math.exp(-((lh - lr) ** 2) / (2 * sigma**2))
            for k in range(n):
                val = sum(min(w, vr[k].get(g, 0.0)) * vr[k].get(g, 0.0) for g, w in vh[k].items())
                if nh[k] != 0 and nr[k] != 0:
                    val /= nh[k] * nr[k]
                total[k] += val * damp
        scores.append(float(np.mean(total)) / len(rs) * 10.0)
    arr = np.array(scores)
    value: Any = arr if average is None else float(arr.mean())
    return MetricResult("cider", "CIDEr-D", value, {"max_order": n, "sigma": sigma})
