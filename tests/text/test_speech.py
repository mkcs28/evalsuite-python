"""Word and character error rate: identical to jiwer, on both backends."""

import random

import pytest

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError
from evalsuite.text import speech

jiwer = pytest.importorskip("jiwer")


def _corpus(seed):
    rng = random.Random(seed)  # noqa: S311 - test data
    words = ["the", "a", "cat", "dog", "sat", "on", "mat", "big", "red", "blue", "Hello", "", "world\tx"]
    n = rng.randint(1, 6)
    refs = [" ".join(rng.choice(words) for _ in range(rng.randint(0, 12))) for _ in range(n)]
    hyps = [" ".join(rng.choice(words) for _ in range(rng.randint(0, 12))) for _ in range(n)]
    return refs, hyps


@pytest.mark.parametrize("seed", range(40))
def test_matches_jiwer(seed):
    refs, hyps = _corpus(seed)
    assert float(es.wer(refs, hyps)) == float(jiwer.wer(refs, hyps))
    assert float(es.cer(refs, hyps)) == float(jiwer.cer(refs, hyps))


def test_examples_and_params():
    r = es.wer(["hello  world foo"], ["helo world"])
    assert float(r) == pytest.approx(2 / 3)
    assert r.params == {"edits": 2, "reference_words": 3}
    assert es.cer(["ab c"], ["abd c"]).params["reference_chars"] == 4
    assert float(es.wer([""], ["x y"])) == 2.0  # empty reference: number of insertions, as jiwer
    assert float(es.wer([""], [""])) == 0.0


def test_pure_python_matches_core(monkeypatch):
    refs, hyps = _corpus(99)
    fast = (float(es.wer(refs, hyps)), float(es.cer(refs, hyps)))
    monkeypatch.setattr(speech, "core", None)
    assert (float(es.wer(refs, hyps)), float(es.cer(refs, hyps))) == fast


def test_validation():
    with pytest.raises(InputValidationError):
        es.wer(["a"], ["a", "b"])
    with pytest.raises(InputValidationError):
        es.cer("abc", "abc")
