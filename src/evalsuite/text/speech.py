"""Speech recognition: word and character error rate, as jiwer computes them.

Module notes and examples: docs/modules.md#evalsuitetextspeech.
"""

from __future__ import annotations

import re
from typing import Any

from .._native import Vocab, core
from ..core.exceptions import InputValidationError
from ..core.registry import metric
from ..core.result import MetricResult
from ._common import as_texts

__all__ = ["wer", "cer"]

_SPACES = re.compile(r"\s\s+")


def _words(s: str) -> list[str]:
    # jiwer's default: collapse runs of whitespace, strip, split on single spaces.
    return [w for w in _SPACES.sub(" ", s).strip().split(" ") if w]


def _chars(s: str) -> list[str]:
    return list(s.strip())  # jiwer's default for CER: strip, then every character (inner spaces included)


def _levenshtein(a: list[int], b: list[int]) -> int:
    if not a:
        return len(b)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        diag, row[0] = row[0], i + 1
        for j, y in enumerate(b):
            up = row[j + 1]
            row[j + 1] = min(diag if x == y else diag + 1, up + 1, row[j] + 1)
            diag = up
    return row[-1]


def _error_rate(references: Any, predictions: Any, unit: str) -> tuple[float, int, int]:
    refs = as_texts(references, "references")
    preds = as_texts(predictions, "predictions")
    if len(refs) != len(preds):
        raise InputValidationError(f"references and predictions differ in length ({len(refs)} vs {len(preds)}).")
    split = _words if unit == "word" else _chars
    vocab = Vocab()
    r = [vocab.encode(split(t)) for t in refs]
    h = [vocab.encode(split(t)) for t in preds]
    if core is not None:
        edits, length = core.levenshtein_corpus(r, h)
    else:
        edits = sum(_levenshtein(a, b) for a, b in zip(r, h))
        length = sum(len(a) for a in r)
    # As jiwer: with empty references the rate is the number of inserted units.
    value = float(edits) / length if length else float(edits)
    return value, int(edits), int(length)


@metric("text")
def wer(references: Any, predictions: Any) -> MetricResult:
    """Corpus word error rate: (substitutions + deletions + insertions) / reference words, identical to
    ``jiwer.wer`` with its default text handling (whitespace collapsed and stripped, case kept)."""
    value, edits, n = _error_rate(references, predictions, "word")
    return MetricResult("wer", "WER", value, {"edits": edits, "reference_words": n})


@metric("text")
def cer(references: Any, predictions: Any) -> MetricResult:
    """Corpus character error rate, identical to ``jiwer.cer`` with its default text handling (stripped; inner
    spaces count as characters)."""
    value, edits, n = _error_rate(references, predictions, "char")
    return MetricResult("cer", "CER", value, {"edits": edits, "reference_chars": n})
