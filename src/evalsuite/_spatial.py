"""Nearest neighbours, fixed-radius pairs, binary erosion and exact optimal transport, written from scratch.

``nearest`` and ``pairs_within`` are the reference for the compiled k-d tree (``rust/evalsuite-core/src/
kdtree.rs``): squared distances are summed over the axes in order and rooted at the end, ties in the nearest
search go to the smallest index, and pairs are ``i < j`` with distance <= r. The compiled core is used when it is
available; both give identical results. ``transport_cost`` solves the transportation problem exactly
(successive shortest paths with potentials), which is what earth mover's distance needs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._native import array_view, core

__all__ = ["nearest", "pairs_within", "binary_erosion_full", "transport_cost"]


def _sq(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Squared distances between rows of ``a`` (m × d) and ``b`` (n × d), summed over the axes in order."""
    s = np.zeros((a.shape[0], b.shape[0]))
    for k in range(a.shape[1]):
        t = a[:, k, None] - b[None, :, k]
        s += t * t
    return s


def nearest(data: Any, queries: Any) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """For each row of ``queries``, the Euclidean distance to its nearest row of ``data`` and that row's index."""
    x = np.ascontiguousarray(data, dtype=np.float64)
    q = np.ascontiguousarray(queries, dtype=np.float64)
    if x.ndim != 2 or q.ndim != 2 or x.shape[1] != q.shape[1] or x.shape[0] == 0:
        raise ValueError("data and queries must be non-empty 2-D arrays with the same number of columns.")
    if q.shape[0] == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    c = core
    if c is not None and x.shape[1] > 0:
        _x, vx = array_view(x, np.float64)
        _q, vq = array_view(q, np.float64)
        d, i = c.kd_nearest(vx, vq, x.shape[1])
        return np.frombuffer(d, dtype=np.float64).copy(), np.asarray(i, dtype=np.int64)
    dist = np.empty(q.shape[0])
    idx = np.empty(q.shape[0], dtype=np.int64)
    step = max(1, 4_000_000 // max(x.shape[0], 1))
    for s in range(0, q.shape[0], step):
        d2 = _sq(q[s : s + step], x)
        j = np.argmin(d2, axis=1)  # first minimum: the smallest index among ties
        idx[s : s + step] = j
        dist[s : s + step] = np.sqrt(d2[np.arange(j.size), j])
    return dist, idx


def pairs_within(data: Any, r: float) -> list[tuple[int, int]]:
    """Every pair ``i < j`` of rows of ``data`` within Euclidean distance ``r``, sorted."""
    x = np.ascontiguousarray(data, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("data must be a 2-D array.")
    n = x.shape[0]
    if n < 2:
        return []
    c = core
    if c is not None and x.shape[1] > 0:
        _x, vx = array_view(x, np.float64)
        return [(int(a), int(b)) for a, b in c.kd_pairs(vx, x.shape[1], float(r))]
    # sweep along axis 0: only rows whose first coordinates differ by at most r can be within r
    order = np.argsort(x[:, 0], kind="mergesort")
    xs = x[order, 0]
    hi = np.searchsorted(xs, xs + r, side="right")
    out: list[tuple[int, int]] = []
    for a in range(n):
        if hi[a] <= a + 1:
            continue
        cand = order[a + 1 : hi[a]]
        i = int(order[a])
        d = np.sqrt(_sq(x[i : i + 1], x[cand])[0])
        for j in cand[d <= r].tolist():
            out.append((i, j) if i < j else (j, i))
    out.sort()
    return out


def binary_erosion_full(mask: NDArray[np.bool_], iterations: int) -> NDArray[np.bool_]:
    """Erosion by the full (3^ndim) neighbourhood, ``iterations`` times, with the outside as background (SciPy's
    ``binary_erosion`` with ``generate_binary_structure(ndim, ndim)`` and ``border_value=0``).
    That is a cube of half-width ``iterations``, which is separable: one 1-D window test per axis."""
    out: NDArray[np.bool_] = np.asarray(mask, dtype=bool)
    w = int(iterations)
    if w <= 0:
        same: NDArray[np.bool_] = out.copy()
        return same
    for ax in range(out.ndim):
        n = out.shape[ax]
        if 2 * w + 1 > n:  # the window never fits: everything erodes
            return np.zeros(out.shape, dtype=bool)
        # a pixel survives when every pixel within ``w`` along this axis is set: AND of the 2w shifted copies
        keep = out.copy()
        src = np.moveaxis(out, ax, 0)
        dst = np.moveaxis(keep, ax, 0)
        for sh in range(1, w + 1):
            dst[: n - sh] &= src[sh:]  # neighbour sh steps ahead
            dst[sh:] &= src[: n - sh]  # and behind
        dst[:w] = False  # windows that reach past the edge (outside counts as background)
        dst[n - w :] = False
        out = keep
    res: NDArray[np.bool_] = np.ascontiguousarray(out)
    return res


def transport_cost(a: Any, b: Any, cost: Any) -> float:
    """Minimum total cost of moving the mass ``a`` (n) onto ``b`` (m) with per-unit costs ``cost`` (n × m), where
    Σa = Σb: the optimal value of the transportation linear programme (earth mover's distance).

    Successive shortest paths with node potentials (Dijkstra on reduced costs): each augmentation moves the most
    mass the cheapest route allows and empties a supply or fills a demand, so at most n + m of them are needed."""
    sup = np.array(a, dtype=np.float64)
    dem = np.array(b, dtype=np.float64)
    c = np.ascontiguousarray(cost, dtype=np.float64)
    n, m = c.shape
    if core is not None and n and m:
        _a, va = array_view(np.ascontiguousarray(sup), np.float64)
        _b, vb = array_view(np.ascontiguousarray(dem), np.float64)
        _c, vc = array_view(c, np.float64)
        return float(core.transport_cost(va, vb, vc))
    tol = 1e-15 * max(float(np.cumsum(sup)[-1]), 1.0)  # strictly sequential sums, as the compiled solver
    flow = np.zeros((n, m))
    pot_s = np.zeros(n)  # potentials of supply nodes
    pot_d = c.min(axis=0)  # of demand nodes (reduced costs c + pot_s − pot_d >= 0)
    for _ in range(4 * (n + m) + 10):
        active = sup > tol
        if not active.any():
            break
        # Dijkstra over the bipartite residual graph from every supply with mass left
        dist_s = np.where(active, 0.0, math.inf)
        dist_d = np.full(m, math.inf)
        prev_d = np.full(m, -1)  # supply node feeding each demand node on the shortest path
        prev_s = np.full(n, -1)  # demand node whose backward edge reaches each supply node
        done_s = np.zeros(n, dtype=bool)
        done_d = np.zeros(m, dtype=bool)
        while True:
            ds = np.where(done_s, math.inf, dist_s)
            dd = np.where(done_d, math.inf, dist_d)
            i, j = int(np.argmin(ds)), int(np.argmin(dd))
            if ds[i] == math.inf and dd[j] == math.inf:
                break
            if ds[i] <= dd[j]:
                done_s[i] = True
                red = c[i] + pot_s[i] - pot_d
                cand = dist_s[i] + np.maximum(red, 0.0)
                better = (~done_d) & (cand < dist_d)
                dist_d[better] = cand[better]
                prev_d[better] = i
            else:
                done_d[j] = True
                if dem[j] > tol:
                    continue  # a sink: paths end here
                back = flow[:, j] > tol  # residual edge demand j -> supply i where flow can be undone
                red = pot_d[j] - c[:, j] - pot_s
                cand = dist_d[j] + np.maximum(red, 0.0)
                better = back & (~done_s) & (cand < dist_s)
                dist_s[better] = cand[better]
                prev_s[better] = j
        sinks = np.flatnonzero((dem > tol) & np.isfinite(dist_d))
        if sinks.size == 0:  # pragma: no cover - balanced problems always have a path
            break
        t = int(sinks[np.argmin(dist_d[sinks])])
        fin_s = np.isfinite(dist_s)
        fin_d = np.isfinite(dist_d)
        # path back from t; bottleneck
        path: list[tuple[int, int, int]] = []  # (+1 forward i->j | -1 backward j->i, i, j)
        j = t
        amt = dem[t]
        while True:
            i = int(prev_d[j])
            path.append((1, i, j))
            if prev_s[i] < 0:
                amt = min(amt, sup[i])
                break
            j2 = int(prev_s[i])
            path.append((-1, i, j2))
            amt = min(amt, flow[i, j2])
            j = j2
        for kind, i, j in path:
            flow[i, j] += amt if kind == 1 else -amt
        sup[path[-1][1]] -= amt
        dem[t] -= amt
        # potentials: shift by shortest distances (capped at the sink's) so reduced costs stay >= 0
        cap = dist_d[t]
        pot_s += np.minimum(np.where(fin_s, dist_s, cap), cap)
        pot_d += np.minimum(np.where(fin_d, dist_d, cap), cap)
    return float(np.cumsum((flow * c).ravel())[-1])  # (Python 3.12+ sum() compensates; cumsum does not)
