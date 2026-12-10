"""Differential fuzzer: the compiled core and the pure-Python code must give the same answer.

Replays the calls recorded by ``fuzz_api.py`` with *valid but awkward* variants of each array argument (signed
zeros, ties, constant values, tiny and large scales, integer and list input, reversed and doubled data, a
single element) in two processes, one with the compiled core and one with ``EVALSUITE_PURE_PYTHON=1``, and
reports every call whose result (its exact repr) or error type differs. Where both backends agree on an error,
nothing is reported: that is the fuzz_api.py fuzzer's job.

    python scripts/fuzz_api.py        # once, to record the calls
    python scripts/diff_fuzz.py       # every function; exit 1 on differences
    python scripts/diff_fuzz.py f1 mae
"""

# ruff: noqa: S112, S301, S603
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

SAMPLES = Path(tempfile.gettempdir()) / "evalsuite_fuzz_samples.pkl"
SRC = str(Path(__file__).resolve().parents[1] / "src")
PER_FUNCTION = 3  # recorded calls per function
# Results that legitimately differ between runs (timings, caches, randomness without a seed, update checks).
VOLATILE = {
    "bayes_compare",
    "cache_info",
    "calibration_report",
    "multilabel_report",
    "html_report",
    "check_for_update",
    "auto_report",
    "profile_metric",
    "benchmark_metrics",
    "timeit_metric",
    "cpu_info",  # reports the backend itself
}


def _variants(v: Any) -> dict[str, Any]:
    import numpy as np

    if isinstance(v, np.ndarray):
        a = v
    elif isinstance(v, (list, tuple)) and v and isinstance(v[0], (int, float)) and not isinstance(v[0], bool):
        a = np.asarray(v)
    else:
        return {}
    if a.ndim == 0 or a.size == 0 or a.dtype.kind not in "biuf":
        return {}
    out: dict[str, Any] = {"reversed": a[::-1].copy(), "doubled": np.concatenate([a, a]), "list": a.tolist()}
    if a.dtype.kind == "f":
        z = a.copy()
        z[z == 0] = -0.0
        out["negzero"] = z
        out["ties"] = np.round(a, 1)
        out["tiny"] = a * 1e-150
        out["large"] = a * 1e150
        out["const"] = np.full_like(a, a.flat[0])
        if np.all(np.isfinite(a)) and np.all(a == np.round(a)):
            out["int"] = a.astype(np.int64)
    elif a.dtype.kind in "iu":
        out["float"] = a.astype(float)
        out["int32"] = a.astype(np.int32)
    return out


def _outcome(fn: Any, a: list[Any], k: dict[str, Any]) -> str:
    import numpy as np

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = fn(*a, **k)
    except Exception as e:
        return f"!{type(e).__name__}"
    try:
        if isinstance(r, np.ndarray):
            return "array:" + r.dtype.str + ":" + str(r.shape) + ":" + r.tobytes().hex()
        return repr(r)
    except Exception as e:  # a repr that fails is a finding of its own
        return f"!repr:{type(e).__name__}"


def worker(names: list[str], out: str) -> None:
    import evalsuite as es

    samples = pickle.loads(SAMPLES.read_bytes())
    res: dict[str, str] = {}
    for name in names:
        fn = getattr(es, name, None)
        if fn is None:
            continue
        for i, blob in enumerate(samples.get(name, [])[:PER_FUNCTION]):
            try:
                a, k = pickle.loads(blob) if isinstance(blob, bytes) else blob
            except Exception:
                continue
            res[f"{name}#{i}:base"] = _outcome(fn, list(a), dict(k))
            for pos, v in enumerate(a):
                for label, nv in _variants(v).items():
                    b = list(a)
                    b[pos] = nv
                    res[f"{name}#{i}:arg{pos}:{label}"] = _outcome(fn, b, dict(k))
            for key, v in k.items():
                for label, nv in _variants(v).items():
                    kk = dict(k)
                    kk[key] = nv
                    res[f"{name}#{i}:{key}:{label}"] = _outcome(fn, list(a), kk)
    Path(out).write_bytes(pickle.dumps(res))


def main(argv: list[str]) -> int:
    if not SAMPLES.exists():
        print("No recorded calls: run python scripts/fuzz_api.py first.")
        return 2
    samples = pickle.loads(SAMPLES.read_bytes())
    names = argv or sorted(n for n in samples if n not in VOLATILE)
    outs = []
    with tempfile.TemporaryDirectory() as tmp:
        for pure in (False, True):
            env = dict(os.environ, PYTHONPATH=SRC)
            env.pop("EVALSUITE_PURE_PYTHON", None)
            if pure:
                env["EVALSUITE_PURE_PYTHON"] = "1"
            out = str(Path(tmp) / f"r{int(pure)}.pkl")
            subprocess.run([sys.executable, __file__, "--worker", out, *names], env=env, cwd=tmp, check=True)
            outs.append(pickle.loads(Path(out).read_bytes()))
    core, pure = outs
    diffs = sorted(k for k in core if core[k] != pure.get(k))
    for k in diffs:
        print(f"{k}\n  core: {core[k][:300]}\n  pure: {pure[k][:300]}")
    print(f"{len(core)} calls, {len(diffs)} differences")
    return 1 if diffs else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(sys.argv[3:], sys.argv[2])
    else:
        sys.exit(main(sys.argv[1:]))
