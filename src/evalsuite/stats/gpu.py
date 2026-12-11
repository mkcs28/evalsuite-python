"""``resampling="gpu"``: bootstrap resamples drawn and counted on a GPU, for confusion-matrix metrics.

Uses the GPU library already installed (PyTorch with CUDA, CuPy, or JAX on a GPU), no new dependency. For each
batch of resamples the GPU draws the indices, gathers every model's (true, predicted) pair codes and counts them
per resample (``bincount``); only the small table of counts (resamples × classes²) comes back, and the usual
exact formulas turn it into metric values on the CPU. Counts are integers, so given the draws they are exact;
the draws come from the GPU library's own generator (reproducible with ``random_state`` on the same library),
so the intervals are statistically equivalent to, not identical with, the NumPy ones. Every metric of a
``compare`` call shares the same GPU resamples (paired), as on the CPU.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ..core.exceptions import InputValidationError
from ._resolve import MetricCall

__all__ = ["gpu_distributions", "gpu_backend"]

_BATCH_ELEMENTS = 1 << 24  # indices per batch on the GPU (128 MB of int64)


class _Backend:
    """The few array operations needed, for one GPU library."""

    def __init__(self, name: str, xp: Any, device: Any) -> None:
        self.name, self.xp, self.device = name, xp, device

    def put(self, a: NDArray[Any]) -> Any:
        if self.name == "torch":
            return self.xp.as_tensor(a, device=self.device)
        if self.name == "jax":
            import jax

            return jax.device_put(a, self.device)
        return self.xp.asarray(a)

    def rng(self, seed: int) -> Any:
        if self.name == "torch":
            return self.xp.Generator(device=self.device).manual_seed(seed)
        if self.name == "jax":
            import jax

            return [jax.random.PRNGKey(seed)]
        return self.xp.random.default_rng(seed)

    def randint(self, rng: Any, high: int, shape: tuple[int, int]) -> Any:
        if self.name == "torch":
            return self.xp.randint(0, high, shape, generator=rng, device=self.device)
        if self.name == "jax":
            import jax

            rng[0], key = jax.random.split(rng[0])
            return jax.random.randint(key, shape, 0, high)
        return rng.integers(0, high, size=shape)

    def counts(self, codes: Any, idx: Any, k2: int) -> NDArray[np.uint64]:
        rows = idx.shape[0]
        if self.name == "torch":
            offsets = self.xp.arange(rows, device=self.device)[:, None] * k2
            flat = (codes[idx] + offsets).reshape(-1)
            out = self.xp.bincount(flat, minlength=rows * k2).cpu().numpy()
        elif self.name == "jax":
            offsets = self.xp.arange(rows)[:, None] * k2
            out = np.asarray(self.xp.bincount((codes[idx] + offsets).reshape(-1), length=rows * k2))
        else:
            offsets = self.xp.arange(rows)[:, None] * k2
            out = self.xp.bincount((codes[idx] + offsets).reshape(-1), minlength=rows * k2).get()
        table: NDArray[np.uint64] = np.asarray(out, dtype=np.uint64).reshape(rows, k2)
        return table

    def take(self, positions: Any, draws: Any) -> Any:
        return positions[draws]

    def concat(self, parts: list[Any]) -> Any:
        if self.name == "torch":
            return self.xp.cat(parts, dim=1)
        return self.xp.concatenate(parts, axis=1)


def gpu_backend() -> _Backend:
    """The first usable GPU library: PyTorch with CUDA, then CuPy, then JAX on a GPU. ``EVALSUITE_GPU_ALLOW_CPU=1``
    also accepts a CPU device (for testing the GPU code path on machines without one)."""
    allow_cpu = os.environ.get("EVALSUITE_GPU_ALLOW_CPU") == "1"
    try:
        import torch

        if torch.cuda.is_available():
            return _Backend("torch", torch, torch.device("cuda"))
        if allow_cpu:
            return _Backend("torch", torch, torch.device("cpu"))
    except ImportError:
        pass
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() > 0:
            return _Backend("cupy", cupy, None)
    except Exception:  # noqa: S110 - no CuPy, or no CUDA device
        pass
    try:
        import jax
        import jax.numpy as jnp

        gpus = [d for d in jax.devices() if d.platform == "gpu"]
        if gpus or allow_cpu:
            return _Backend("jax", jnp, (gpus or jax.devices())[0])
    except ImportError:
        pass
    raise InputValidationError(
        "resampling='gpu' needs a GPU and a GPU library: PyTorch with CUDA, CuPy, or JAX with GPU support."
    )


def gpu_distributions(
    calls: list[MetricCall], n: int, n_resamples: int, seed: int, strata: Optional[NDArray[Any]]
) -> list[tuple[NDArray[np.float64], int]]:
    """Every call's metric on ``n_resamples`` GPU resamples (the same resamples for all calls)."""
    for c in calls:
        if c._codes is None:
            raise InputValidationError(
                f"resampling='gpu' supports confusion-matrix metrics (accuracy, precision, recall, F1, MCC, ...); "
                f"{getattr(c.fn, '__name__', 'this metric')} needs the CPU path."
            )
    be = gpu_backend()
    codes = [be.put(np.ascontiguousarray(c._codes, dtype=np.int64)) for c in calls]
    groups = None
    if strata is not None:
        _, inverse = np.unique(strata, return_inverse=True)
        groups = [be.put(np.flatnonzero(inverse == g).astype(np.int64)) for g in range(int(inverse.max()) + 1)]
    rng = be.rng(seed)
    step = max(1, min(n_resamples, _BATCH_ELEMENTS // max(1, n)))
    parts: list[list[NDArray[np.float64]]] = [[] for _ in calls]
    failed = [0] * len(calls)
    for done in range(0, n_resamples, step):
        rows = min(step, n_resamples - done)
        if groups is None:
            idx = be.randint(rng, n, (rows, n))
        else:  # stratified: each class resampled within itself, as on the CPU
            idx = be.concat(
                [be.take(g, be.randint(rng, int(g.shape[0]), (rows, int(g.shape[0])))) for g in groups]
            )
        for k, (call, code) in enumerate(zip(calls, codes)):
            counts = be.counts(code, idx, call._k * call._k)
            vals = call.batch_from_counts(counts)
            if vals is None:
                vals = np.empty(rows)
                for b in range(rows):
                    try:
                        vals[b] = call.from_counts(counts[b])
                    except Exception:
                        vals[b] = np.nan
            else:  # resamples with a single distinct pair: from their counts, one by one
                for b in np.flatnonzero(np.count_nonzero(counts, axis=1) < 2).tolist():
                    try:
                        vals[b] = call.from_counts(counts[b])
                    except Exception:
                        vals[b] = np.nan
            parts[k].append(vals)
            failed[k] += int(np.isnan(vals).sum())
    return [(np.concatenate(p), f) for p, f in zip(parts, failed)]
