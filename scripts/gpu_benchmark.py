"""Time bootstrap intervals on the CPU and on the GPU (``resampling="gpu"``) and check they agree.

Run on a machine with a CUDA GPU and PyTorch, CuPy or JAX installed:

    python scripts/gpu_benchmark.py --sizes 10000 100000 1000000 --resamples 2000 --json gpu.json

For each size it times ``es.compare`` with three models and four confusion-matrix metrics both ways, prints
the speed-up, and checks the GPU intervals against the CPU ones (they use different random draws, so they
agree to within Monte Carlo error, not bit for bit). Exits 1 if no GPU library is found.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError
from evalsuite.stats.gpu import gpu_backend


def _data(n: int, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    models = {f"m{i}": np.where(rng.random(n) < 0.8 + 0.05 * i, y, 1 - y) for i in range(3)}
    return y, models


def _time(fn: object, repeat: int) -> tuple[float, object]:
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()  # type: ignore[operator]
        best = min(best, time.perf_counter() - t0)
    return best, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    try:
        backend = gpu_backend().name
    except InputValidationError as e:
        print(e)
        return 1
    print(f"GPU backend: {backend}; evalsuite {es.__version__}")
    metrics = ["accuracy", "f1", "mcc", "balanced_accuracy"]
    rows = []
    for n in args.sizes:
        y, models = _data(n, 0)

        def run(resampling: str, y: np.ndarray = y, models: dict[str, np.ndarray] = models) -> object:
            return es.compare(
                y, models, metrics=metrics, n_resamples=args.resamples, random_state=0, resampling=resampling
            )

        run("gpu")  # warm-up: library start-up and kernel compilation
        t_cpu, cpu = _time(lambda: run("native"), args.repeat)
        t_gpu, gpu = _time(lambda: run("gpu"), args.repeat)
        worst = 0.0
        for m in models:
            for k in metrics:
                a, b = cpu.estimate(m, k), gpu.estimate(m, k)  # type: ignore[attr-defined]
                width = max(a["high"] - a["low"], 1e-12)
                worst = max(worst, abs(a["low"] - b["low"]) / width, abs(a["high"] - b["high"]) / width)
        ok = worst < 0.25  # endpoints within a quarter of the interval width: Monte Carlo noise
        rows.append({"n": n, "cpu_s": t_cpu, "gpu_s": t_gpu, "speedup": t_cpu / t_gpu, "max_rel_diff": worst})
        print(
            f"n={n:>9,}  cpu {t_cpu:8.3f}s  gpu {t_gpu:8.3f}s  x{t_cpu / t_gpu:6.1f}  "
            f"endpoint diff {worst:.3f} of width {'ok' if ok else 'CHECK'}"
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"backend": backend, "version": es.__version__, "rows": rows}, fh, indent=1)
    return 0 if all(r["max_rel_diff"] < 0.25 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
