"""WordNet 3.0 synset lookup without NLTK, for SPICE's synonym matching.

``data/wordnet30.txt.xz`` holds WordNet's lemma index (lemma -> synset names, per part of speech) and its
exception lists, extracted from the Princeton WordNet 3.0 database (licence in ``data/WORDNET_LICENSE``).
``synset_names(word)`` returns what ``{s.name() for s in nltk.corpus.wordnet.synsets(word)}`` returns: the word
is lower-cased, and for nouns, verbs, adjectives and adverbs in turn reduced to its base forms by WordNet's
"morphy" (the exception list, else one pass of the detachment rules), keeping the forms that are in the index.
"""

from __future__ import annotations

import lzma
from functools import lru_cache
from importlib import resources

__all__ = ["synset_names"]

_POS = ("n", "v", "a", "r")
_RULES = {
    "n": [("s", ""), ("ses", "s"), ("ves", "f"), ("xes", "x"), ("zes", "z"), ("ches", "ch"), ("shes", "sh"),
          ("men", "man"), ("ies", "y")],
    "v": [("s", ""), ("ies", "y"), ("es", "e"), ("es", ""), ("ed", "e"), ("ed", ""), ("ing", "e"), ("ing", "")],
    "a": [("er", ""), ("est", ""), ("er", "e"), ("est", "e")],
    "r": [],
}  # fmt: skip


@lru_cache(maxsize=1)
def _data() -> tuple[list[str], dict[str, dict[str, list[int]]], dict[str, dict[str, list[str]]]]:
    raw = resources.files("evalsuite.text").joinpath("data/wordnet30.txt.xz").read_bytes()
    lines = lzma.decompress(raw).decode("utf-8").split("\n")
    i = 1  # line 0 is a comment
    n = int(lines[i].split()[1])
    names = lines[i + 1 : i + 1 + n]
    i += 1 + n
    index: dict[str, dict[str, list[int]]] = {}
    exceptions: dict[str, dict[str, list[str]]] = {}
    for _ in range(4):
        _, pos, count = lines[i].split()
        part = {}
        for line in lines[i + 1 : i + 1 + int(count)]:
            lemma, *ids = line.split(" ")
            part[lemma] = [int(x, 16) for x in ids]
        index[pos] = part
        i += 1 + int(count)
    for _ in range(4):
        _, pos, count = lines[i].split()
        exc = {}
        for line in lines[i + 1 : i + 1 + int(count)]:
            form, *bases = line.split(" ")
            exc[form] = bases
        exceptions[pos] = exc
        i += 1 + int(count)
    return names, index, exceptions


def _morphy(form: str, pos: str, index: dict[str, list[int]], exceptions: dict[str, list[str]]) -> list[str]:
    if form in exceptions:
        forms = exceptions[form]
    else:
        forms = [form[: -len(old)] + new for old, new in _RULES[pos] if form.endswith(old)]
    out: list[str] = []
    for f in [form, *forms]:
        if f in index and f not in out:
            out.append(f)
    return out


@lru_cache(maxsize=65536)
def synset_names(word: str) -> frozenset[str]:
    """Names of the WordNet 3.0 synsets of ``word`` (any part of speech), e.g. ``dog.n.01``."""
    names, index, exceptions = _data()
    w = word.lower()
    return frozenset(
        names[k] for p in _POS for form in _morphy(w, p, index[p], exceptions[p]) for k in index[p][form]
    )
