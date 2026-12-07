"""The compiled core and the pure-Python implementations give bit-identical results on random data.

The same script runs twice, in fresh processes, with and without the core; every result's repr must match.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from evalsuite import _native

SCRIPT = r"""
import warnings
import numpy as np
import evalsuite as es

warnings.simplefilter("ignore")
out = []
for seed in range(25):
    rng = np.random.default_rng(seed)
    n = int(rng.choice([5, 40, 300, 2000]))
    y = rng.integers(0, 2, n)
    p = np.where(rng.random(n) < 0.8, y, 1 - y)
    s = np.clip(y * 0.5 + rng.random(n) * 0.5, 0, 1)
    yk = rng.integers(0, 4, n)
    pk = np.where(rng.random(n) < 0.6, yk, rng.integers(0, 4, n))
    yr = rng.normal(size=n)
    pr = yr + rng.normal(size=n)
    calls = [
        lambda: es.f1(yk, pk, average="macro"),
        lambda: es.mcc(y, p),
        lambda: es.roc_auc(y, s),
        lambda: es.average_precision(y, s),
        lambda: es.log_loss(y, s),
        lambda: es.cohen_kappa(yk, pk, weights="quadratic"),
        lambda: es.mae(yr, pr),
        lambda: es.r2(yr, pr),
        lambda: es.mann_whitney_test(yr, pr),
        lambda: es.wilcoxon_test(yr, pr),
        lambda: es.crps(yr, ensemble=pr[:, None] + rng.normal(size=(n, 9))),
        lambda: es.bootstrap_ci("f1", y, p, n_resamples=200, random_state=seed),
        lambda: es.bootstrap_ci("roc_auc", y, y_prob=s, n_resamples=200, random_state=seed),
        lambda: es.bootstrap_ci("rmse", yr, pr, n_resamples=200, random_state=seed),
        lambda: es.delong_test(y, s, np.clip(s + rng.normal(size=n) * 0.1, 0, 1)),
        lambda: es.bleu([["the cat is on the mat"]] * 3, ["the cat sat on the mat", "a cat", "the mat"]),
    ]
    for call in calls:
        try:
            out.append(repr(call()))
        except Exception as e:
            out.append(type(e).__name__ + ": " + str(e))
print("\n".join(out))
"""


def _run(pure: bool) -> str:
    env = {**os.environ, "EVALSUITE_PURE_PYTHON": "1" if pure else "0", "EVALSUITE_NO_UPDATE_CHECK": "1"}
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-c", SCRIPT]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)  # noqa: S603
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


@pytest.mark.skipif(_native.core is None, reason="needs the compiled core")
def test_core_and_pure_python_agree_bit_for_bit():
    core, pure = _run(False).splitlines(), _run(True).splitlines()
    assert len(core) == len(pure) > 300
    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(core, pure)) if a != b]
    assert not diffs, diffs[:5]
