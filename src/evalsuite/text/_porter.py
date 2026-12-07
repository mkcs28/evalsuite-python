"""The Porter stemmer (Porter, 1980) with the extensions NLTK applies by default, written for EvalSuite.

METEOR's stem stage matches words by their Porter stems; NLTK's METEOR uses ``PorterStemmer()`` in its default
``NLTK_EXTENSIONS`` mode, so this follows exactly those rules (checked word for word against NLTK in the test
suite). The extensions to the 1980 paper are:

- a small table of irregular forms (sky/skies, dying, lying, tying, news, innings, outings, cannings, howe,
  proceed, exceed, succeed);
- words of two letters or fewer are returned unchanged;
- step 1a: four-letter ``-ies`` → ``-ie``; step 1b: ``-ied`` → ``-ie`` (four letters) or ``-i``;
- step 1c: ``y`` → ``i`` only after a consonant that is not the first letter;
- step 2: ``-alli`` is reduced first and step 2 repeated; ``bli`` → ``ble`` (not ``abli``); ``fulli`` → ``ful``;
  ``logi`` → ``log``;
- the "ends consonant–vowel–consonant" test also accepts a two-letter vowel–consonant word.

Martin Porter's algorithm description: https://tartarus.org/martin/PorterStemmer/
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

__all__ = ["porter_stem"]

_VOWELS = frozenset("aeiou")

_IRREGULAR = {
    "skies": "sky",
    "sky": "sky",
    "dying": "die",
    "lying": "lie",
    "tying": "tie",
    "news": "news",
    "innings": "inning",
    "inning": "inning",
    "outings": "outing",
    "outing": "outing",
    "cannings": "canning",
    "canning": "canning",
    "howe": "howe",
    "proceed": "proceed",
    "exceed": "exceed",
    "succeed": "succeed",
}


def _is_consonant(word: str, i: int) -> bool:
    """A letter is a consonant unless it is a vowel; ``y`` is a consonant when the run of y's it ends follows a
    vowel an even number of letters back (the classic definition, counted over runs of y)."""
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch != "y":
        return True
    negate = False
    while i > 0 and word[i] == "y":
        negate = not negate
        i -= 1
    return (word[i] not in _VOWELS) != negate


def _flags(word: str) -> list[bool]:
    """Consonant flags left to right (``y`` is a consonant at the start or after a vowel)."""
    out: list[bool] = []
    for i, ch in enumerate(word):
        if ch in _VOWELS:
            out.append(False)
        elif ch == "y":
            out.append(True if i == 0 else not out[i - 1])
        else:
            out.append(True)
    return out


def _measure(stem: str) -> int:
    """m in [C](VC)^m[V]: the number of vowel-to-consonant transitions."""
    fl = _flags(stem)
    return sum(1 for a, b in zip(fl, fl[1:]) if not a and b)


def _has_vowel(stem: str) -> bool:
    return not all(_flags(stem))


def _double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _cvc(word: str) -> bool:
    n = len(word)
    if (
        n >= 3
        and _is_consonant(word, n - 3)
        and not _is_consonant(word, n - 2)
        and _is_consonant(word, n - 1)
        and word[-1] not in "wxy"
    ):
        return True
    return n == 2 and not _is_consonant(word, 0) and _is_consonant(word, 1)


_Cond = Optional[Callable[[str], bool]]


def _rules(word: str, rules: list[tuple[str, str, _Cond]]) -> str:
    """Apply the first rule whose suffix matches (``*d`` = ends in a double consonant); a matching rule whose
    condition fails stops the list, leaving the word unchanged."""
    for suffix, replacement, cond in rules:
        if suffix == "*d":
            if _double_consonant(word):
                stem = word[:-2]
                return stem + replacement if cond is None or cond(stem) else word
            continue
        if word.endswith(suffix):
            stem = word[: len(word) - len(suffix)]
            return stem + replacement if cond is None or cond(stem) else word
    return word


def _m_pos(stem: str) -> bool:
    return _measure(stem) > 0


def _m_gt1(stem: str) -> bool:
    return _measure(stem) > 1


def _step1a(w: str) -> str:
    if w.endswith("ies") and len(w) == 4:
        return w[:-3] + "ie"
    return _rules(w, [("sses", "ss", None), ("ies", "i", None), ("ss", "ss", None), ("s", "", None)])


def _step1b(w: str) -> str:
    if w.endswith("ied"):
        return w[:-3] + ("ie" if len(w) == 4 else "i")
    if w.endswith("eed"):
        stem = w[:-3]
        return stem + "ee" if _measure(stem) > 0 else w
    inter: Optional[str] = None
    for suffix in ("ed", "ing"):
        if w.endswith(suffix):
            cand = w[: len(w) - len(suffix)]
            if _has_vowel(cand):
                inter = cand
                break
    if inter is None:
        return w
    last = inter[-1] if inter else ""
    return _rules(
        inter,
        [
            ("at", "ate", None),
            ("bl", "ble", None),
            ("iz", "ize", None),
            ("*d", last, lambda _s: last not in ("l", "s", "z")),
            ("", "e", lambda s: _measure(s) == 1 and _cvc(s)),
        ],
    )


def _step1c(w: str) -> str:
    return _rules(w, [("y", "i", lambda s: len(s) > 1 and _is_consonant(s, len(s) - 1))])


def _step2(w: str) -> str:
    if w.endswith("alli") and _m_pos(w[:-4]):
        return _step2(w[:-4] + "al")
    rules: list[tuple[str, str, _Cond]] = [
        ("ational", "ate", _m_pos),
        ("tional", "tion", _m_pos),
        ("enci", "ence", _m_pos),
        ("anci", "ance", _m_pos),
        ("izer", "ize", _m_pos),
        ("bli", "ble", _m_pos),
        ("alli", "al", _m_pos),
        ("entli", "ent", _m_pos),
        ("eli", "e", _m_pos),
        ("ousli", "ous", _m_pos),
        ("ization", "ize", _m_pos),
        ("ation", "ate", _m_pos),
        ("ator", "ate", _m_pos),
        ("alism", "al", _m_pos),
        ("iveness", "ive", _m_pos),
        ("fulness", "ful", _m_pos),
        ("ousness", "ous", _m_pos),
        ("aliti", "al", _m_pos),
        ("iviti", "ive", _m_pos),
        ("biliti", "ble", _m_pos),
        ("fulli", "ful", _m_pos),
        ("logi", "log", lambda _s: _m_pos(w[:-3])),
    ]
    return _rules(w, rules)


def _step3(w: str) -> str:
    return _rules(
        w,
        [
            ("icate", "ic", _m_pos),
            ("ative", "", _m_pos),
            ("alize", "al", _m_pos),
            ("iciti", "ic", _m_pos),
            ("ical", "ic", _m_pos),
            ("ful", "", _m_pos),
            ("ness", "", _m_pos),
        ],
    )


def _step4(w: str) -> str:
    return _rules(
        w,
        [
            ("al", "", _m_gt1),
            ("ance", "", _m_gt1),
            ("ence", "", _m_gt1),
            ("er", "", _m_gt1),
            ("ic", "", _m_gt1),
            ("able", "", _m_gt1),
            ("ible", "", _m_gt1),
            ("ant", "", _m_gt1),
            ("ement", "", _m_gt1),
            ("ment", "", _m_gt1),
            ("ent", "", _m_gt1),
            ("ion", "", lambda s: _measure(s) > 1 and s[-1:] in ("s", "t")),
            ("ou", "", _m_gt1),
            ("ism", "", _m_gt1),
            ("ate", "", _m_gt1),
            ("iti", "", _m_gt1),
            ("ous", "", _m_gt1),
            ("ive", "", _m_gt1),
            ("ize", "", _m_gt1),
        ],
    )


def _step5a(w: str) -> str:
    if w.endswith("e"):
        stem = w[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _cvc(stem)):
            return stem
    return w


def _step5b(w: str) -> str:
    return _rules(w, [("ll", "l", lambda _s: _measure(w[:-1]) > 1)])


def porter_stem(word: str, to_lowercase: bool = True) -> str:
    """The Porter stem of ``word`` (NLTK's default rules)."""
    stem = word.lower() if to_lowercase else word
    if stem in _IRREGULAR:
        return _IRREGULAR[stem]
    if len(word) <= 2:
        return stem
    for step in (_step1a, _step1b, _step1c, _step2, _step3, _step4, _step5a, _step5b):
        stem = step(stem)
    return stem
