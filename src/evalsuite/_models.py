"""Clustered-data models written from their estimating equations, so ``clustered_comparison`` needs no statsmodels.

``gee_exchangeable`` is a port of statsmodels' ``GEE`` with an exchangeable working correlation (same starting
GLM fit by IRLS, same update and stopping rules, same robust sandwich covariance), so it returns statsmodels'
numbers. ``lmm_random_intercept`` fits a linear mixed model with one random intercept per cluster by restricted
maximum likelihood: σ² is profiled out and the variance ratio λ = τ²/σ² is found by a bounded one-dimensional
search, then β̂ = (Σ Xᵢ'Vᵢ⁻¹Xᵢ)⁻¹ Σ Xᵢ'Vᵢ⁻¹yᵢ with Vᵢ⁻¹ ∝ I − λ/(1 + λnᵢ) J.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["FitResult", "gee_exchangeable", "lmm_random_intercept"]

_FEPS = float(np.finfo(float).eps)


@dataclass(frozen=True)
class FitResult:
    params: NDArray[np.float64]
    bse: NDArray[np.float64]
    pvalues: NDArray[np.float64]
    converged: bool
    boundary: bool = False


def _clean(p: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.clip(p, _FEPS, 1.0 - _FEPS)


class _Family:
    def __init__(self, binomial: bool) -> None:
        self.binomial = binomial

    def link(self, mu: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.binomial:
            p = _clean(mu)
            return np.asarray(np.log(p / (1.0 - p)))
        return mu

    def inverse(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(1.0 / (1 + np.exp(-z))) if self.binomial else z

    def inverse_deriv(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.binomial:
            t = np.exp(z)
            return np.asarray(t / (1 + t) ** 2)
        return np.ones_like(z)

    def deriv(self, mu: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.binomial:
            p = _clean(mu)
            return np.asarray(1.0 / (p * (1 - p)))
        return np.ones_like(mu)

    def variance(self, mu: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.binomial:
            p = _clean(mu)
            return np.asarray(p * (1 - p))
        return np.ones_like(mu)

    def starting_mu(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        return (y + 0.5) / 2 if self.binomial else (y + y.mean()) / 2.0

    def deviance(self, y: NDArray[np.float64], mu: NDArray[np.float64], scale: float) -> float:
        if self.binomial:
            a = _clean(y / mu)
            b = _clean((1 - y) / (1 - mu))
            return float(np.sum(2 * (y * np.log(a) + (1 - y) * np.log(b))))
        return float(np.sum((y - mu) ** 2)) / scale


def _glm_start(y: NDArray[np.float64], x: NDArray[np.float64], fam: _Family) -> NDArray[np.float64]:
    """GLM by IRLS, as statsmodels ``GLM.fit()`` (deviance convergence, tol 1e-8; final pinv WLS solve)."""
    n, k = x.shape

    def scale_of(mu: NDArray[np.float64]) -> float:
        if fam.binomial:
            return 1.0
        return float(np.sum((y - mu) ** 2 / fam.variance(mu))) / float(n - k)

    mu = fam.starting_mu(y)
    lin = fam.link(mu)
    dev = [math.inf, fam.deviance(y, mu, scale_of(mu))]
    w = np.ones(n)
    z = lin
    for it in range(100):
        w = 1.0 / (fam.deriv(mu) ** 2 * fam.variance(mu))
        z = lin + fam.deriv(mu) * (y - mu)
        sw = np.sqrt(w)
        params = np.linalg.lstsq(x * sw[:, None], z * sw, rcond=-1)[0]
        lin = x @ params
        mu = fam.inverse(lin)
        dev.append(fam.deviance(y, mu, scale_of(mu)))
        if np.allclose(dev[it + 1], dev[it + 2], atol=1e-8, rtol=0.0):
            break
    sw = np.sqrt(w)
    return np.asarray(np.linalg.pinv(x * sw[:, None]) @ (z * sw), dtype=np.float64)


def gee_exchangeable(
    y: NDArray[np.float64], x: NDArray[np.float64], groups: NDArray[Any], *, binomial: bool
) -> FitResult:
    """GEE with an exchangeable working correlation and robust (sandwich) standard errors; logit link for a
    binary ``y`` (``binomial=True``), identity otherwise. Port of statsmodels' ``GEE.fit()`` defaults."""
    fam = _Family(binomial)
    n, k = x.shape
    labels, inv = np.unique(groups, return_inverse=True)
    idx = [np.flatnonzero(inv == g) for g in range(labels.size)]
    ys = [y[i] for i in idx]
    xs = [x[i] for i in idx]
    params = _glm_start(y, x, fam)
    dep = 0.0

    def means(b: NDArray[np.float64]) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        out = []
        for xi in xs:
            lp = xi @ b
            out.append((fam.inverse(lp), lp))
        return out

    def solve(expval: NDArray[np.float64], sdev: NDArray[np.float64], rhs: NDArray[np.float64]) -> Any:
        kk = len(expval)
        c = dep / (1.0 - dep)
        c /= 1.0 + dep * (kk - 1)
        if rhs.ndim == 1:
            x1 = rhs / sdev
            out = x1 / (1.0 - dep)
            out -= c * sum(x1)
            return out / sdev
        x1 = rhs / sdev[:, None]
        out = x1 / (1.0 - dep)
        out -= c * x1.sum(0)
        return out / sdev[:, None]

    def pieces(cached: list[Any]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        bmat: Any = 0
        score: Any = 0
        cmat: Any = 0
        for i in range(len(xs)):
            expval, lpr = cached[i]
            resid = ys[i] - expval
            dmat = xs[i] * fam.inverse_deriv(lpr)[:, None]
            sdev = np.sqrt(fam.variance(expval))
            vd = solve(expval, sdev, dmat)
            vr = solve(expval, sdev, resid)
            bmat = bmat + np.dot(dmat.T, vd)
            s_i = np.dot(dmat.T, vr)
            score = score + s_i
            cmat = cmat + np.outer(s_i, s_i)
        return np.asarray(bmat), np.asarray(score), np.asarray(cmat)

    def scale_of(cached: list[Any]) -> float:
        if binomial:
            return 1.0
        sc = 0.0
        fsum = 0.0
        for i in range(len(xs)):
            expval, _ = cached[i]
            r = (ys[i] - expval) / np.sqrt(fam.variance(expval))
            sc += float(np.sum(r**2))
            fsum += len(r)
        return float(sc / (fsum * (n - k) / float(n)))

    cached = means(params)
    del_params = -1.0
    n_assoc = 0
    for _ in range(60):
        bmat, score, _c = pieces(cached)
        try:
            update = np.linalg.solve(bmat, score)
        except np.linalg.LinAlgError:
            update = np.dot(np.linalg.pinv(bmat), score)
        params = params + update
        cached = means(params)
        del_params = float(np.sqrt(np.sum(score**2)))
        if del_params < 1e-6 and n_assoc > 0:
            break
        # exchangeable update of the working correlation (statsmodels ``Exchangeable.update``)
        rs_sum = 0.0
        sc = 0.0
        fsum1 = fsum2 = n_pairs = 0.0
        for i in range(len(xs)):
            expval, _ = cached[i]
            r = (ys[i] - expval) / np.sqrt(fam.variance(expval))
            ssr = float(np.sum(r * r))
            sc += ssr
            fsum1 += len(ys[i])
            rs_sum += (float(r.sum()) ** 2 - ssr) / 2
            npr = 0.5 * len(r) * (len(r) - 1)
            fsum2 += npr
            n_pairs += npr
        sc /= fsum1 * (n - k) / float(n)
        rs_sum /= sc
        den = fsum2 * (n_pairs - k) / float(n_pairs) if n_pairs > 0 else 0.0
        dep = rs_sum / den if den > 0 else 0.0  # too few within-cluster pairs: independence
        n_assoc += 1  # noqa: SIM113 - counts association updates (the loop may stop before one)
    bmat, _s, cmat = pieces(cached)
    try:
        bmati = np.linalg.inv(bmat)
    except np.linalg.LinAlgError:
        bmati = np.linalg.pinv(bmat)
    cov = bmati @ cmat @ bmati
    bse = np.sqrt(np.diag(cov))
    zval = params / bse
    from ._special import ndtr

    pv = 2 * np.asarray(ndtr(-np.abs(zval)), dtype=np.float64)
    _ = scale_of  # the robust covariance does not depend on the scale
    return FitResult(params, bse, pv, del_params < 1e-6)


def lmm_random_intercept(y: NDArray[np.float64], x: NDArray[np.float64], groups: NDArray[Any]) -> FitResult:
    """Linear mixed model y = Xβ + uᵢ + ε with one random intercept per cluster, by REML."""
    n, k = x.shape
    labels, inv = np.unique(groups, return_inverse=True)
    g = labels.size
    ni = np.bincount(inv, minlength=g).astype(np.float64)
    # per-cluster sums let every λ be evaluated in O(k²) after one pass
    sx = np.zeros((g, k))
    np.add.at(sx, inv, x)
    sy = np.bincount(inv, weights=y, minlength=g)
    xtx = x.T @ x
    xty = x.T @ y
    yty = float(y @ y)

    def parts(lam: float) -> tuple[float, NDArray[np.float64], NDArray[np.float64], float]:
        c = lam / (1.0 + lam * ni)  # V⁻¹ ∝ I − c J per cluster
        a = xtx - (sx * c[:, None]).T @ sx
        b = xty - (sx * c[:, None]).T @ sy
        beta = np.linalg.solve(a, b)
        q = yty - float(np.sum(c * sy * sy)) - 2 * float(beta @ b) + float(beta @ a @ beta)
        q = max(q, 0.0)
        logdet_v = float(np.sum(np.log1p(lam * ni)))
        _sign, logdet_a = np.linalg.slogdet(a)
        obj = (n - k) * math.log(q / (n - k)) + logdet_v + float(logdet_a)
        return obj, beta, a, q

    from ._special import ndtr
    from ._stats import minimize_scalar_bounded

    res = minimize_scalar_bounded(lambda t: parts(math.exp(t))[0], (-20.0, 12.0), xatol=1e-12)
    lam = math.exp(res.x)
    boundary = parts(0.0)[0] <= res.fun
    if boundary:
        lam = 0.0
    _obj, beta, a, q = parts(lam)
    if boundary or lam < 1e-10:
        # the cluster variance is estimated at zero: ordinary least squares (statsmodels' Hessian is singular here)
        cov = q / (n - k) * np.linalg.inv(a)
    else:
        cov = _lmm_cov(x, y, inv, ni, sx, lam, beta, n, k)
    bse = np.sqrt(np.diag(cov))
    pv = 2 * np.asarray(ndtr(-np.abs(beta / bse)), dtype=np.float64)
    return FitResult(np.asarray(beta), bse, pv, True, boundary or lam < 1e-8)


def _lmm_cov(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    inv: NDArray[np.intp],
    ni: NDArray[np.float64],
    sx: NDArray[np.float64],
    psi: float,
    beta: NDArray[np.float64],
    n: int,
    k: int,
) -> NDArray[np.float64]:
    """Covariance of β̂ from the observed information of the REML log-likelihood in (β, ψ), ψ = τ²/σ² — the
    random-intercept case of statsmodels' ``MixedLM.hessian`` (cross terms between β and ψ included)."""
    r = y - x @ beta
    g = ni.size
    sr = np.bincount(inv, weights=r, minlength=g)
    srr = np.bincount(inv, weights=r * r, minlength=g)
    d = 1.0 + ni * psi
    c = psi / d
    xtvix = x.T @ x - (sx * c[:, None]).T @ sx
    rvir = float(np.sum(srr - c * sr * sr))
    s_ = ni / d  # 1'V⁻¹1 per cluster
    w = sx / d[:, None]  # X'V⁻¹1
    t = sr / d  # 1'V⁻¹r
    hess_fere = (w * t[:, None]).sum(axis=0)
    xtax = w.T @ w
    bb = float(np.sum(t * t))
    dd = float(np.sum(2 * t * t * s_))
    hess_re = float(np.sum(s_ * s_)) / 2
    ff = 2 * (w * s_[:, None]).T @ w
    fac = n - k
    hess_fe = -fac * xtvix / rvir
    hess_re = hess_re - 0.5 * fac * (dd / rvir - bb * bb / rvir**2)
    hess_fere = -fac * hess_fere / rvir
    ql = np.linalg.solve(xtvix, xtax)
    hess_re += 0.5 * (float(np.sum(ql.T * ql)) - float(np.trace(np.linalg.solve(xtvix, ff))))
    hess = np.zeros((k + 1, k + 1))
    hess[:k, :k] = hess_fe
    hess[:k, k] = hess_fere
    hess[k, :k] = hess_fere
    hess[k, k] = hess_re
    cov: NDArray[np.float64] = np.linalg.inv(-hess)[:k, :k]
    return cov
