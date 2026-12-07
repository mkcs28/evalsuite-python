"""A SciPy-compatible subset of ``scipy.stats`` written from the formulas, so EvalSuite needs no SciPy.

Only what EvalSuite uses is here, with SciPy's names, arguments and defaults, so ``from . import _stats as
stats`` is a drop-in replacement. Each function follows SciPy's algorithm (the same exact / asymptotic choices,
tie corrections and tolerances), so results agree with SciPy to rounding; ``tests/test_scratch_stats.py``
checks every one against SciPy over many inputs. SciPy is BSD-licensed; algorithms ported from it are noted.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from . import _special as sp

__all__ = [
    "norm",
    "t",
    "f",
    "chi2",
    "beta",
    "binom",
    "nct",
    "studentized_range",
    "kstwo",
    "rankdata",
    "pearsonr",
    "spearmanr",
    "linregress",
    "binomtest",
    "wilcoxon",
    "mannwhitneyu",
    "kruskal",
    "friedmanchisquare",
    "chi2_contingency",
    "ks_2samp",
    "wasserstein_distance",
    "ttest_ind",
]


# ----------------------------------------------------------------------------------------------- results


@dataclass(frozen=True)
class _Result:
    statistic: float
    pvalue: float

    def __iter__(self) -> Any:
        return iter((self.statistic, self.pvalue))

    def __getitem__(self, i: int) -> float:
        return (self.statistic, self.pvalue)[i]


@dataclass(frozen=True)
class LinregressResult:
    slope: float
    intercept: float
    rvalue: float
    pvalue: float
    stderr: float
    intercept_stderr: float

    def __iter__(self) -> Any:
        return iter((self.slope, self.intercept, self.rvalue, self.pvalue, self.stderr))


@dataclass(frozen=True)
class Chi2ContingencyResult:
    statistic: float
    pvalue: float
    dof: int
    expected_freq: NDArray[np.float64]

    def __iter__(self) -> Any:
        return iter((self.statistic, self.pvalue, self.dof, self.expected_freq))


# ----------------------------------------------------------------------------------------- distributions


def _out(x: Any) -> Any:
    return float(x) if np.ndim(x) == 0 else np.asarray(x, dtype=np.float64)


class _Frozen:
    """A distribution with its parameters fixed, as ``scipy.stats.norm(loc, scale)`` or ``scipy.stats.t(df)``."""

    def __init__(self, dist: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self._d, self._a, self._k = dist, args, kwargs

    def __getattr__(self, name: str) -> Any:
        fn = getattr(self._d, name)
        return lambda x: fn(x, *self._a, **self._k)


class _Dist:
    def __call__(self, *args: Any, **kwargs: Any) -> _Frozen:
        return _Frozen(self, args, kwargs)


class _Norm(_Dist):
    """The standard normal (``loc`` / ``scale`` supported)."""

    @staticmethod
    def cdf(x: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(sp.ndtr((np.asarray(x, dtype=np.float64) - loc) / scale))

    @staticmethod
    def sf(x: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(sp.norm_sf((np.asarray(x, dtype=np.float64) - loc) / scale))

    @staticmethod
    def ppf(q: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(np.asarray(sp.ndtri(q)) * scale + loc)

    @staticmethod
    def isf(q: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(-np.asarray(sp.ndtri(q)) * scale + loc)

    @staticmethod
    def pdf(x: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(np.asarray(sp.norm_pdf((np.asarray(x, dtype=np.float64) - loc) / scale)) / scale)


class _T(_Dist):
    """Student's t with ``df`` degrees of freedom (``loc`` / ``scale`` supported)."""

    @staticmethod
    def cdf(x: Any, df: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(sp.t_cdf((np.asarray(x, dtype=np.float64) - loc) / scale, df))

    @staticmethod
    def sf(x: Any, df: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(sp.t_sf((np.asarray(x, dtype=np.float64) - loc) / scale, df))

    @staticmethod
    def ppf(q: Any, df: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(np.asarray(sp.t_ppf(q, df)) * scale + loc)

    @staticmethod
    def isf(q: Any, df: Any, loc: float = 0.0, scale: float = 1.0) -> Any:
        return _out(-np.asarray(sp.t_ppf(q, df)) * scale + loc)


class _F(_Dist):
    @staticmethod
    def cdf(x: Any, dfn: Any, dfd: Any) -> Any:
        return _out(sp.f_cdf(x, dfn, dfd))

    @staticmethod
    def sf(x: Any, dfn: Any, dfd: Any) -> Any:
        return _out(sp.f_sf(x, dfn, dfd))

    @staticmethod
    def ppf(q: Any, dfn: Any, dfd: Any) -> Any:
        return _out(sp.f_ppf(q, dfn, dfd))


class _Chi2(_Dist):
    @staticmethod
    def cdf(x: Any, df: Any) -> Any:
        return _out(sp.chi2_cdf(x, df))

    @staticmethod
    def sf(x: Any, df: Any) -> Any:
        return _out(sp.chi2_sf(x, df))

    @staticmethod
    def ppf(q: Any, df: Any) -> Any:
        return _out(sp.chi2_ppf(q, df))


class _Beta(_Dist):
    @staticmethod
    def ppf(q: Any, a: Any, b: Any) -> Any:
        return _out(sp.beta_ppf(q, a, b))

    @staticmethod
    def cdf(x: Any, a: Any, b: Any) -> Any:
        return _out(sp.betainc(a, b, x))


class _Binom(_Dist):
    @staticmethod
    def cdf(k: Any, n: Any, p: Any) -> Any:
        return _out(sp.binom_cdf(k, n, p))

    @staticmethod
    def sf(k: Any, n: Any, p: Any) -> Any:
        return _out(sp.binom_sf(k, n, p))

    @staticmethod
    def pmf(k: Any, n: Any, p: Any) -> Any:
        return _out(sp.binom_pmf(k, n, p))


norm = _Norm()
t = _T()
f = _F()
chi2 = _Chi2()
beta = _Beta()
binom = _Binom()


# ----------------------------------------------------------------------------------------------- ranks


def _rank1_native(a: NDArray[Any], method: str) -> Optional[NDArray[np.float64]]:
    """The compiled core's radix-sort ranks (the same values as below), or None when it does not apply."""
    from ._native import array_view, core

    if core is None or a.shape[0] < 256 or a.shape[0] >= 2**32 or method not in _RANK_METHODS:
        return None
    kind = a.dtype.kind
    if kind == "f" and a.dtype.itemsize <= 8:
        x = a.astype(np.float64, copy=False)
        if np.isnan(x).any():  # NaN ordering is left to NumPy's sort
            return None
        code = "f"
    elif kind in "bi" or (kind == "u" and a.dtype.itemsize < 8):
        x, code = a.astype(np.int64, copy=False), "i"
    else:
        return None
    _keep, view = array_view(x, np.float64 if code == "f" else np.int64)  # _keep holds the memory
    return np.frombuffer(core.rankdata(view, code, method), dtype=np.float64)


_RANK_METHODS = ("average", "min", "max", "dense", "ordinal")


def _rank1(a: NDArray[Any], method: str) -> NDArray[np.float64]:
    n = a.shape[0]
    if n == 0:
        return np.zeros(0)
    fast = _rank1_native(a, method)
    if fast is not None:
        return fast
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = s[1:] != s[:-1]
    if a.dtype.kind == "f":  # NaN never equals itself; keep each NaN in its own group as SciPy does not tie them
        pass
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], n)  # exclusive
    grp = np.cumsum(new) - 1
    if method == "average":
        val = (starts + ends + 1) / 2.0
    elif method == "min":
        val = starts + 1.0
    elif method == "max":
        val = ends.astype(np.float64)
    elif method == "dense":
        val = np.arange(1, starts.size + 1, dtype=np.float64)
    elif method == "ordinal":
        out = np.empty(n)
        out[order] = np.arange(1, n + 1)
        return out
    else:
        raise ValueError(f"unknown method {method!r}")
    out = np.empty(n)
    out[order] = val[grp]
    return out


def rankdata(a: Any, method: str = "average", *, axis: Optional[int] = None) -> NDArray[np.float64]:
    """Ranks of ``a`` (1 = smallest), ties by ``method`` ("average", "min", "max", "dense", "ordinal")."""
    arr = np.asarray(a)
    if axis is None:
        return _rank1(arr.ravel(), method)
    if method == "average" and arr.ndim == 2 and arr.dtype.kind in "biuf" and 1 <= arr.shape[axis] <= 64:
        rows = arr if axis in (1, -1) else arr.T
        if np.all(np.isfinite(rows)):
            # Short rows (models per data set, raters per item): count, for each value, the values below it and
            # equal to it in its row, all rows at once. The average rank is then (2·below + equal + 1) / 2, the
            # same numbers the sort-based ranking gives.
            below = (rows[:, :, None] > rows[:, None, :]).sum(axis=2)
            equal = (rows[:, :, None] == rows[:, None, :]).sum(axis=2)
            out = (2 * below + equal + 1) / 2.0
            return np.asarray(out if axis in (1, -1) else out.T, dtype=np.float64)
    return np.apply_along_axis(_rank1, axis, arr, method)


def _tie_counts(a: NDArray[Any]) -> NDArray[np.float64]:
    _, c = np.unique(a, return_counts=True)
    return c.astype(np.float64)


# --------------------------------------------------------------------------------------- correlations


def _corr_p(r: float, n: int) -> float:
    """Two-sided p-value of a correlation r over n pairs (the exact beta / t null of Pearson's r)."""
    if n < 3 or not math.isfinite(r):
        return math.nan
    ab = n / 2 - 1
    # SciPy: p = 2 * beta(ab, ab, loc=-1, scale=2).sf(|r|) = 2 * I_{(1−|r|)/2}(ab, ab)
    x = (1 - abs(r)) / 2
    return min(1.0, 2 * float(sp.betainc(ab, ab, x)))


def pearsonr(x: Any, y: Any) -> _Result:
    """Pearson's r and its two-sided p-value (SciPy's algorithm: normalised centred vectors)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    n = a.shape[0]
    if n != b.shape[0] or n < 2:
        raise ValueError("x and y must have the same length, at least 2.")
    xm = a - a.mean()
    ym = b - b.mean()
    nx = float(np.linalg.norm(xm))
    ny = float(np.linalg.norm(ym))
    if nx == 0 or ny == 0:
        return _Result(math.nan, math.nan)
    r = float(np.dot(xm / nx, ym / ny))
    r = max(min(r, 1.0), -1.0)
    return _Result(r, _corr_p(r, n) if n > 2 else 1.0)


def spearmanr(a: Any, b: Any) -> _Result:
    """Spearman's ρ (Pearson's r of average ranks) with the t-approximation p-value, as SciPy."""
    x = np.asarray(a)
    y = np.asarray(b)
    n = x.shape[0]
    rx = rankdata(x)
    ry = rankdata(y)
    xm = rx - rx.mean()
    ym = ry - ry.mean()
    den = math.sqrt(float(np.dot(xm, xm)) * float(np.dot(ym, ym)))
    if den == 0:
        return _Result(math.nan, math.nan)
    rho = float(np.dot(xm, ym)) / den
    rho = max(min(rho, 1.0), -1.0)
    dof = n - 2
    with np.errstate(divide="ignore"):
        tt = rho * math.sqrt(dof / ((rho + 1.0) * (1.0 - rho))) if abs(rho) < 1 else math.copysign(math.inf, rho)
    p = 2 * float(sp.t_sf(abs(tt), dof)) if dof > 0 else math.nan
    return _Result(rho, p)


def linregress(x: Any, y: Any) -> LinregressResult:
    """Least-squares line, as ``scipy.stats.linregress``."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    big = max(float(np.max(np.abs(a))) if a.size else 0.0, float(np.max(np.abs(b))) if b.size else 0.0)
    if math.isfinite(big) and big > 1e100:
        # extreme magnitudes would overflow the squares: rescale by a power of two (exact), fit, scale back
        sa = 2.0 ** math.floor(math.log2(float(np.max(np.abs(a))) or 1.0))
        sb = 2.0 ** math.floor(math.log2(float(np.max(np.abs(b))) or 1.0))
        r0 = linregress(a / sa, b / sb)
        return LinregressResult(
            r0.slope * sb / sa,
            r0.intercept * sb,
            r0.rvalue,
            r0.pvalue,
            r0.stderr * sb / sa,
            r0.intercept_stderr * sb,
        )
    n = a.shape[0]
    xmean, ymean = a.mean(), b.mean()
    ssxm = float(np.mean((a - xmean) ** 2))
    ssym = float(np.mean((b - ymean) ** 2))
    ssxym = float(np.mean((a - xmean) * (b - ymean)))
    if ssxm == 0:
        raise ValueError("Cannot calculate a linear regression if all x values are identical")
    r = 0.0 if ssym == 0 else max(min(ssxym / math.sqrt(ssxm * ssym), 1.0), -1.0)
    slope = ssxym / ssxm
    intercept = float(ymean - slope * xmean)
    if n == 2:
        p = 0.0 if b[0] != b[1] else 1.0
        return LinregressResult(slope, intercept, r, p, 0.0, 0.0)
    df = n - 2
    tiny = 1.0e-20
    tt = r * math.sqrt(df / ((1.0 - r + tiny) * (1.0 + r + tiny)))
    p = 2 * float(sp.t_sf(abs(tt), df))
    # products, not **: Python's float power raises OverflowError where a product gives inf (as NumPy and SciPy do)
    slope_stderr = math.sqrt((1 - r * r) * ssym / ssxm / df)
    xm = float(xmean)
    intercept_stderr = slope_stderr * math.sqrt(ssxm + xm * xm)
    return LinregressResult(slope, intercept, r, p, slope_stderr, intercept_stderr)


# --------------------------------------------------------------------------------------------- binomial


def binomtest(k: int, n: int, p: float = 0.5, alternative: str = "two-sided") -> _Result:
    """Exact binomial test (SciPy's two-sided rule: outcomes no more likely than the observed one, relative
    tolerance 1e-7). ``statistic`` is k / n."""
    k, n = int(k), int(n)
    if n < 1 or k < 0 or k > n or not 0 <= p <= 1:
        raise ValueError("binomtest needs 0 <= k <= n, n >= 1 and 0 <= p <= 1.")
    if alternative == "less":
        pval = sp._bdtr(k, n, p)
    elif alternative == "greater":
        pval = sp._binom_sf(k - 1, n, p)
    elif alternative == "two-sided":
        d = sp._binom_pmf(k, n, p)
        rerr = 1 + 1e-7
        if k < p * n:
            ix = _binary_search(lambda x1: -sp._binom_pmf(x1, n, p), -d * rerr, math.ceil(p * n), n)
            y = n - ix + int(d * rerr == sp._binom_pmf(ix, n, p))
            pval = sp._bdtr(k, n, p) + sp._binom_sf(n - y, n, p)
        else:
            ix = _binary_search(lambda x1: sp._binom_pmf(x1, n, p), d * rerr, 0, math.floor(p * n))
            y = ix + 1
            pval = sp._bdtr(y - 1, n, p) + sp._binom_sf(k - 1, n, p)
        pval = min(1.0, pval)
    else:
        raise ValueError(f"alternative {alternative!r} not recognised")
    return _Result(k / n, float(pval))


def _binary_search(a: Callable[[int], float], d: float, lo: int, hi: int) -> int:
    """SciPy's ``_binary_search_for_binom_tst``: i in [lo, hi] with a(i) <= d < a(i + 1)."""
    while lo < hi:
        mid = lo + (hi - lo) // 2
        midval = a(mid)
        if midval < d:
            lo = mid + 1
        elif midval > d:
            hi = mid - 1
        else:
            return mid
    return lo if a(lo) <= d else lo - 1


# -------------------------------------------------------------------------------------- rank-based tests


def _wilcoxon_pmf(n: int) -> NDArray[np.float64]:
    """Null distribution of the signed-rank statistic T⁺ for n pairs (SciPy's ``_get_wilcoxon_distr``)."""
    c = np.ones(1, dtype=np.float64)
    for k in range(1, n + 1):
        prev = c
        c = np.zeros(k * (k + 1) // 2 + 1, dtype=np.float64)
        m = len(prev)
        c[:m] = prev * 0.5
        c[-m:] += prev * 0.5
    return c


def _wilcoxon_cdf(k: int, n: int) -> float:
    pmf = _wilcoxon_pmf(n)
    mn = n * (n + 1) / 4
    if k <= mn:
        return float(pmf[: k + 1].sum()) if k >= 0 else 0.0
    return 1 - float(pmf[k + 1 :].sum())


def _wilcoxon_sf(k: int, n: int) -> float:
    pmf = _wilcoxon_pmf(n)
    mn = n * (n + 1) / 4
    if k <= mn:
        return float(pmf[max(k, 0) :].sum())
    return 1 - float(pmf[:k].sum())


def _rank_with_ties(a: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average ranks (NaN last, each NaN its own group) and the tie-group sizes."""
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    n = a.shape[0]
    new = np.ones(n, dtype=bool)
    if n > 1:
        new[1:] = s[1:] != s[:-1]
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], n)
    grp = np.cumsum(new) - 1
    ranks = np.empty(n)
    ranks[order] = ((starts + ends + 1) / 2.0)[grp]
    return ranks, (ends - starts).astype(np.float64)


def _wilcoxon_stat(d: NDArray[np.float64], zero_method: str) -> tuple[float, float, float, float, int, bool]:
    zeros = d == 0
    dd = np.where(zeros, np.nan, d) if zero_method == "wilcox" else d
    count = int(np.count_nonzero(~np.isnan(dd)))
    r, t = _rank_with_ties(np.abs(dd))
    r_plus = float(np.sum((dd > 0) * r))
    r_minus = float(np.sum((dd < 0) * r))
    has_ties = bool(np.any(t > 1))
    if zero_method == "zsplit":
        rz = float(np.sum(zeros * r)) / 2
        r_plus += rz
        r_minus += rz
    mn = count * (count + 1.0) * 0.25
    se = count * (count + 1.0) * (2.0 * count + 1.0)
    if zero_method == "pratt":
        n0 = float(np.count_nonzero(zeros))
        mn -= n0 * (n0 + 1.0) * 0.25
        se -= n0 * (n0 + 1.0) * (2.0 * n0 + 1.0)
        if n0 > 0:  # the zeros' tie group (they sort first) is left out of the tie correction
            t = t[1:]
    se = math.sqrt((se - float(np.sum(t**3 - t)) / 2) / 24)
    z = (r_plus - mn) / se if se > 0 else math.nan
    return r_plus, r_minus, se, z, count, has_ties


def _z_p(z: float, alternative: str) -> float:
    if alternative == "less":
        return float(sp.ndtr(z))
    if alternative == "greater":
        return float(sp.ndtr(-z))
    return 2 * float(sp.ndtr(-abs(z)))


def wilcoxon(
    x: Any,
    y: Any = None,
    zero_method: str = "wilcox",
    correction: bool = False,
    alternative: str = "two-sided",
    method: str = "auto",
) -> _Result:
    """Wilcoxon signed-rank test, as ``scipy.stats.wilcoxon`` (same exact / permutation / normal choices)."""
    d = np.asarray(x, dtype=np.float64)
    if y is not None:
        d = d - np.asarray(y, dtype=np.float64)
    if zero_method not in ("wilcox", "pratt", "zsplit"):
        raise ValueError(f"zero_method {zero_method!r} not recognised")
    n = d.shape[0]
    if n == 0:
        return _Result(math.nan, math.nan)
    n_zero = int(np.count_nonzero(d == 0))
    if method == "auto" and n > 50:
        method = "asymptotic"
    r_plus, r_minus, se, z, count, has_ties = _wilcoxon_stat(d, zero_method)
    if method == "auto":
        method = "exact" if not (has_ties or n_zero > 0) else ("permutation" if n <= 13 else "asymptotic")
    if method == "asymptotic":
        if correction:
            sign = 1.0 if alternative == "greater" else -1.0 if alternative == "less" else float(np.sign(z))
            z -= sign * 0.5 / se
        p = _z_p(z, alternative)
    elif method == "exact":
        if alternative == "less":
            p = _wilcoxon_cdf(math.ceil(r_plus), count)
        elif alternative == "greater":
            p = _wilcoxon_sf(math.floor(r_plus), count)
        else:
            p = 2 * min(_wilcoxon_sf(math.floor(r_plus), count), _wilcoxon_cdf(math.ceil(r_plus), count))
            p = min(max(p, 0.0), 1.0)
    else:  # every one of the 2ⁿ sign flips (SciPy's deterministic permutation test for n <= 13)
        signs = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) * -2 + 1
        null = np.array([_wilcoxon_stat(d * s, zero_method)[0] for s in signs])
        gamma = abs(np.finfo(np.float64).eps * 100 * r_plus)
        less = float(np.count_nonzero(null <= r_plus + gamma)) / null.size
        greater = float(np.count_nonzero(null >= r_plus - gamma)) / null.size
        p = less if alternative == "less" else greater if alternative == "greater" else min(less, greater) * 2
        p = min(max(p, 0.0), 1.0)
    stat = min(r_plus, r_minus) if alternative == "two-sided" else r_plus
    return _Result(float(stat), float(p))


class _MWU:
    """Exact null distribution of the Mann–Whitney U (SciPy's ``_MWU``: the frequency recursion of
    Andreas Löffler, computed in integers while they fit)."""

    def __init__(self, n1: int, n2: int) -> None:
        self.n1, self.n2 = min(n1, n2), max(n1, n2)

    def _sigma(self, a: int) -> NDArray[np.int64]:
        n1, n2 = self.n1, self.n2
        s = np.zeros(a + 1, dtype=np.int64)
        for d in range(1, n1 + 1):
            s[d : a + 1 : d] += d
        for d in range(n2 + 1, n2 + n1 + 1):
            s[d : a + 1 : d] -= d
        return s[1:]

    def freqs(self, maxu: int) -> NDArray[np.float64]:
        total = float(math.comb(self.n1 + self.n2, self.n1))
        s = self._sigma(maxu)
        conf: NDArray[Any] = np.zeros(maxu + 1, dtype=np.uint64)
        is_uint = True
        umax = np.iinfo(np.uint64).max
        conf[0] = 1
        for u in range(1, maxu + 1):
            coeffs = s[u - 1 :: -1]
            new = np.dot(conf[:u], coeffs) / u
            if new > umax and is_uint:
                conf = conf.astype(float)
                is_uint = False
            conf[u] = new
        return np.asarray(conf / total, dtype=np.float64)

    def sf(self, k: int) -> float:
        kc = self.n1 * self.n2 - k
        if k < kc:
            pm = self.freqs(k)
            return float(1.0 - np.cumsum(pm)[k] + pm[k])
        return float(np.cumsum(self.freqs(kc))[kc])


def mannwhitneyu(
    x: Any, y: Any, use_continuity: bool = True, alternative: str = "two-sided", method: str = "auto"
) -> _Result:
    """Mann–Whitney U test, as ``scipy.stats.mannwhitneyu`` (exact when a sample has at most 8 values and
    there are no ties, else the tie-corrected normal approximation)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    n1, n2 = a.shape[0], b.shape[0]
    ranks, t = _rank_with_ties(np.concatenate([a, b]))
    u1 = float(ranks[:n1].sum()) - n1 * (n1 + 1) / 2
    u2 = n1 * n2 - u1
    if alternative == "greater":
        u, fac = u1, 1
    elif alternative == "less":
        u, fac = u2, 1
    else:
        u, fac = max(u1, u2), 2
    if method == "auto":
        method = "exact" if (n1 <= 8 or n2 <= 8) and not np.any(t > 1) else "asymptotic"
    if method == "exact":
        p = _MWU(n1, n2).sf(int(u)) * fac
    else:
        n = n1 + n2
        mu = n1 * n2 / 2
        s = math.sqrt(n1 * n2 / 12 * ((n + 1) - float(np.sum(t**3 - t)) / (n * (n - 1))))
        num = u1 - mu
        if use_continuity:
            sign = 1.0 if alternative == "greater" else -1.0 if alternative == "less" else float(np.sign(num))
            num -= 0.5 * sign
        p = _z_p(num / s, alternative) if s > 0 else math.nan
    return _Result(u1, float(min(max(p, 0.0), 1.0)))


def kruskal(*samples: Any) -> _Result:
    """Kruskal–Wallis H test (tie-corrected), as ``scipy.stats.kruskal``."""
    gs = [np.asarray(s, dtype=np.float64) for s in samples]
    n = np.array([g.shape[0] for g in gs])
    alld = np.concatenate(gs)
    ranked, t = _rank_with_ties(alld)
    ties = 1 - float(np.sum(t**3 - t)) / (alld.size**3 - alld.size)
    if ties == 0:
        raise ValueError("All numbers are identical in kruskal")
    j = np.insert(np.cumsum(n), 0, 0)
    ssbn = sum(float(np.sum(ranked[j[i] : j[i + 1]])) ** 2 / n[i] for i in range(len(gs)))
    total = alld.size
    h = (12.0 / (total * (total + 1)) * ssbn - 3 * (total + 1)) / ties
    return _Result(h, float(sp.chdtrc(len(gs) - 1, h)))


def friedmanchisquare(*samples: Any) -> _Result:
    """Friedman test for k >= 3 related samples, as ``scipy.stats.friedmanchisquare``."""
    k = len(samples)
    if k < 3:
        raise ValueError("At least 3 sets of samples must be given for the Friedman test.")
    data = np.column_stack([np.asarray(s, dtype=np.float64) for s in samples])
    n = data.shape[0]
    ranks = np.apply_along_axis(lambda r: _rank_with_ties(r)[0], 1, data)
    ties = 0.0
    for row in data:
        _, c = np.unique(row, return_counts=True)
        c = c[c > 1].astype(np.float64)
        ties += float(np.sum(c * (c * c - 1)))
    c_ = 1 - ties / (k * (k * k - 1) * n)
    ssbn = float(np.sum(ranks.sum(axis=0) ** 2))
    chisq = (12.0 / (k * n * (k + 1)) * ssbn - 3 * n * (k + 1)) / c_
    return _Result(chisq, float(sp.chdtrc(k - 1, chisq)))


def chi2_contingency(observed: Any, correction: bool = True) -> Chi2ContingencyResult:
    """Pearson's χ² test of independence, as ``scipy.stats.chi2_contingency`` (Yates' correction for 1 dof)."""
    obs = np.asarray(observed, dtype=np.float64)
    if np.any(obs < 0):
        raise ValueError("All values in `observed` must be nonnegative.")
    total = obs.sum()
    margins = [obs.sum(axis=tuple(j for j in range(obs.ndim) if j != i)) for i in range(obs.ndim)]
    expected = np.ones_like(obs)
    for i, m in enumerate(margins):
        shape = [1] * obs.ndim
        shape[i] = -1
        expected = expected * m.reshape(shape)
    expected = expected / total ** (obs.ndim - 1)
    if np.any(expected == 0):
        zeropos = tuple(np.argwhere(expected == 0)[0])
        raise ValueError(f"The internally computed table of expected frequencies has a zero element at {zeropos}.")
    dof = int(expected.size - sum(expected.shape) + expected.ndim - 1)
    if dof == 0:
        return Chi2ContingencyResult(0.0, 1.0, 0, expected)
    o = obs
    if dof == 1 and correction:
        diff = expected - obs
        o = obs + np.minimum(0.5, np.abs(diff)) * np.sign(diff)
    stat = float(np.sum((o - expected) ** 2 / expected))
    return Chi2ContingencyResult(stat, float(sp.chdtrc(dof, stat)), dof, expected)


def ttest_ind(a: Any, b: Any, equal_var: bool = True, alternative: str = "two-sided") -> _Result:
    """Two-sample t-test (pooled, or Welch's with ``equal_var=False``)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    n1, n2 = x.shape[0], y.shape[0]
    v1, v2 = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    if equal_var:
        df = n1 + n2 - 2.0
        svar = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
        denom = math.sqrt(svar * (1.0 / n1 + 1.0 / n2))
    else:
        vn1, vn2 = v1 / n1, v2 / n2
        df = (vn1 + vn2) ** 2 / (vn1**2 / (n1 - 1) + vn2**2 / (n2 - 1))
        denom = math.sqrt(vn1 + vn2)
    tt = (float(np.mean(x)) - float(np.mean(y))) / denom
    if alternative == "less":
        p = float(sp.t_cdf(tt, df))
    elif alternative == "greater":
        p = float(sp.t_sf(tt, df))
    else:
        p = 2 * float(sp.t_sf(abs(tt), df))
    return _Result(tt, p)


# ----------------------------------------------------------------------------------- distribution tests


def wasserstein_distance(u_values: Any, v_values: Any) -> float:
    """1-Wasserstein (earth mover's) distance between two samples: ∫ |F_u − F_v|."""
    u = np.asarray(u_values, dtype=np.float64)
    v = np.asarray(v_values, dtype=np.float64)
    us = np.sort(u, kind="mergesort")
    vs = np.sort(v, kind="mergesort")
    allv = np.concatenate((u, v))
    allv.sort(kind="mergesort")
    deltas = np.diff(allv)
    ucdf = us.searchsorted(allv[:-1], "right") / u.size
    vcdf = vs.searchsorted(allv[:-1], "right") / v.size
    return float(np.sum(np.multiply(np.abs(ucdf - vcdf), deltas)))


def jensenshannon(p: Any, q: Any, base: Optional[float] = None) -> float:
    """Jensen–Shannon distance (the square root of the divergence), as ``scipy.spatial.distance``."""
    a = np.asarray(p, dtype=np.float64)
    b = np.asarray(q, dtype=np.float64)
    a = a / np.sum(a, axis=0)
    b = b / np.sum(b, axis=0)
    m = (a + b) / 2.0

    def rel_entr(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where((x > 0) & (y > 0), x * np.log(x / y), np.where((x == 0) & (y >= 0), 0.0, np.inf))
        return np.asarray(out, dtype=np.float64)

    js = float(np.sum(rel_entr(a, m))) + float(np.sum(rel_entr(b, m)))
    if base is not None:
        js /= math.log(base)
    return math.sqrt(js / 2.0)


# --------------------------------------------------------------------------------- Kolmogorov–Smirnov


def _smirnov(n: int, e: float) -> float:
    """One-sided one-sample KS survival P(D⁺ₙ ≥ e) by the exact Birnbaum–Tingey sum, in logs."""
    if e <= 0:
        return 1.0
    if e >= 1:
        return 0.0
    jmax = math.floor(n * (1 - e))
    j = np.arange(jmax + 1, dtype=np.float64)
    lc = np.array([math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) for k in range(jmax + 1)])
    a = 1 - e - j / n
    b = e + j / n
    with np.errstate(divide="ignore"):
        logs = lc + (n - j) * np.log(np.where(a > 0, a, 1.0)) + (j - 1) * np.log(b)
    logs = np.where((a > 0) | (n - j == 0), logs, -np.inf)
    mx = float(np.max(logs))
    return float(min(1.0, e * math.exp(mx) * float(np.sum(np.exp(logs - mx)))))


_STIRLING = [
    -2.955065359477124183e-2,
    6.4102564102564102564e-3,
    -1.9175269175269175269e-3,
    8.4175084175084175084e-4,
    -5.952380952380952381e-4,
    7.9365079365079365079e-4,
    -2.7777777777777777778e-3,
    8.3333333333333333333e-2,
]
_E128 = 128
_EP128 = math.ldexp(1.0, _E128)
_EM128 = math.ldexp(1.0, -_E128)


def _kolmogn_dmtw(n: int, d: float) -> float:
    """Durbin's matrix method (Marsaglia, Tsang & Wang 2003) for P(Dₙ < d); ported from SciPy's _ksstats."""
    if d >= 1.0:
        return 1.0
    nd = n * d
    if nd <= 0.5:
        return 0.0
    k = math.ceil(nd)
    h = k - nd
    m = 2 * k - 1
    hm = np.zeros([m, m])
    intm = np.arange(1, m + 1)
    v = 1.0 - h**intm
    w = np.empty(m)
    fac = 1.0
    for j in range(1, m + 1):
        w[j - 1] = fac
        fac /= j
        v[j - 1] *= fac
    tt = max(2 * h - 1.0, 0) ** m - 2 * h**m
    v[-1] = (1.0 + tt) * fac
    for i in range(1, m):
        hm[i - 1 :, i] = w[: m - i + 1]
    hm[:, 0] = v
    hm[-1, :] = np.flip(v, axis=0)
    hp = np.eye(m)
    nn, expnt, hexp = n, 0, 0
    while nn > 0:
        if nn % 2:
            hp = np.matmul(hp, hm)
            expnt += hexp
        hm = np.matmul(hm, hm)
        hexp *= 2
        if abs(hm[k - 1, k - 1]) > _EP128:
            hm /= _EP128
            hexp += _E128
        nn //= 2
    p = float(hp[k - 1, k - 1])
    for i in range(1, n + 1):
        p = i * p / n
        if abs(p) < _EM128:
            p *= _EP128
            expnt -= _E128
    if expnt != 0:
        p = math.ldexp(p, expnt)
    return p


def _pomeranz_j1j2(i: int, n: int, ll: int, ceilf: int, roundf: int) -> tuple[int, int]:
    if i == 0:
        j1, j2 = -ll - ceilf - 1, ll + ceilf - 1
    else:
        ip1div2, ip1mod2 = divmod(i + 1, 2)
        if ip1mod2 == 0:
            if ip1div2 == n + 1:
                j1, j2 = n - ll - ceilf - 1, n + ll + ceilf - 1
            else:
                j1, j2 = ip1div2 - 1 - ll - roundf - 1, ip1div2 + ll - 1 + ceilf - 1
        else:
            j1, j2 = ip1div2 - 1 - ll - 1, ip1div2 + ll + roundf - 1
    return max(j1 + 2, 0), min(j2, n)


def _kolmogn_pomeranz(n: int, x: float) -> float:
    """Pomeranz's recursion for P(Dₙ < x); ported from SciPy's _ksstats."""
    tq = n * x
    ll = math.floor(tq)
    fr = 1.0 * (tq - ll)
    g = min(fr, 1.0 - fr)
    ceilf = 1 if fr > 0 else 0
    roundf = 1 if fr > 0.5 else 0
    npw = 2 * (ll + 1)
    gp, tgp, omp = np.empty(npw), np.empty(npw), np.empty(npw)
    gp[0] = tgp[0] = omp[0] = 1.0
    expnt = 0
    a1, a2, a3 = g / n, 2 * g / n, (1 - 2 * g) / n
    for m in range(1, npw):
        gp[m] = gp[m - 1] * a1 / m
        tgp[m] = tgp[m - 1] * a2 / m
        omp[m] = omp[m - 1] * a3 / m
    v0 = np.zeros([npw])
    v1 = np.zeros([npw])
    v1[0] = 1
    v0s, v1s = 0, 0
    j1, j2 = _pomeranz_j1j2(0, n, ll, ceilf, roundf)
    for i in range(1, 2 * n + 2):
        k1 = j1
        v0, v1 = v1, v0
        v0s, v1s = v1s, v0s
        v1.fill(0.0)
        j1, j2 = _pomeranz_j1j2(i, n, ll, ceilf, roundf)
        pw = gp if i == 1 or i == 2 * n + 1 else (tgp if i % 2 else omp)
        ln2 = j2 - k1 + 1
        if ln2 > 0:
            conv = np.convolve(v0[k1 - v0s : k1 - v0s + ln2], pw[:ln2])
            cs = j1 - k1
            cl = j2 - j1 + 1
            v1[:cl] = conv[cs : cs + cl]
            if 0 < np.max(v1) < _EM128:
                v1 *= _EP128
                expnt -= _E128
            v1s = v0s + j1 - k1
    ans = float(v1[n - v1s])
    for m in range(1, n + 1):
        if abs(ans) > _EP128:
            ans *= _EM128
            expnt += _E128
        ans *= m
    if expnt != 0:
        ans = math.ldexp(ans, expnt)
    return ans


def _kolmogn_pelzgood(n: int, x: float) -> float:
    """Pelz–Good asymptotic series for P(Dₙ < x); ported from SciPy's _ksstats."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    pi2, pi4, pi6 = math.pi**2, math.pi**4, math.pi**6
    z = math.sqrt(n) * x
    z2, z3, z4, z6 = z**2, z**3, z**4, z**6
    qlog = -pi2 / 8 / z2
    if qlog < -708:
        return 0.0
    q = math.exp(qlog)
    k1a, k1b = -z2, pi2 / 4
    k2a = 6 * z6 + 2 * z4
    k2b = (2 * z4 - 5 * z2) * pi2 / 4
    k2c = pi4 * (1 - 2 * z2) / 16
    k3d = pi6 * (5 - 30 * z2) / 64
    k3c = pi4 * (-60 * z2 + 212 * z4) / 16
    k3b = pi2 * (135 * z4 - 96 * z6) / 4
    k3a = -30 * z6 - 90 * z**8
    kk = np.zeros(4)
    maxk = math.ceil(16 * z / math.pi)
    for k in range(maxk, 0, -1):
        m = 2 * k - 1
        m2, m4, m6 = m**2, m**4, m**6
        qp = np.power(q, 8 * k)
        co = np.array([1.0, k1a + k1b * m2, k2a + k2b * m2 + k2c * m4, k3a + k3b * m2 + k3c * m4 + k3d * m6])
        kk *= qp
        kk += co
    kk *= q
    kk *= math.sqrt(2 * math.pi)
    kk /= np.array([z, 6 * z4, 72 * z**7, 6480 * z**10])
    q = math.exp(-pi2 / 2 / z2)
    ks = np.arange(maxk, 0, -1)
    ks2 = ks**2
    s3z = math.sqrt(3) * z
    kspi = np.pi * ks
    qpw = q**ks2
    kk[2] += float(np.sum(ks2 * qpw)) * pi2 * math.sqrt(2 * math.pi) / (-36 * z3)
    kk[3] += float(np.sum((s3z + kspi) * (s3z - kspi) * ks2 * qpw)) * pi2 * math.sqrt(2 * math.pi) / (216 * z6)
    kk /= np.power(n * 1.0, np.arange(4) / 2.0)
    return float(sum(kk))


def _kolmogn(n: int, x: float, cdf: bool = True) -> float:
    """CDF (or SF) of the two-sided one-sample KS statistic Dₙ — SciPy's ``kstwo`` (Simard & L'Ecuyer 2011)."""

    def sel(c: float, s: float) -> float:
        return min(max(c if cdf else s, 0.0), 1.0)

    if x >= 1.0:
        return sel(1.0, 0.0)
    if x <= 0.0:
        return sel(0.0, 1.0)
    tq = n * x
    if tq <= 1.0:
        if tq <= 0.5:
            return sel(0.0, 1.0)
        if n <= 140:
            prob = float(np.prod(np.arange(1, n + 1) * (1.0 / n) * (2 * tq - 1)))
        else:
            rn = 1.0 / n
            lnf = math.log(n) / 2 - n + math.log(2 * math.pi) / 2 + rn * float(np.polyval(_STIRLING, rn / n))
            prob = math.exp(lnf + n * math.log(2 * tq - 1))
        return sel(prob, 1.0 - prob)
    if tq >= n - 1:
        prob = 2 * (1.0 - x) ** n
        return sel(1 - prob, prob)
    if x >= 0.5:
        prob = 2 * _smirnov(n, x)
        return sel(1.0 - prob, prob)
    nx2 = tq * x
    if n <= 140:
        if nx2 <= 0.754693:
            prob = _kolmogn_dmtw(n, x)
            return sel(prob, 1.0 - prob)
        if nx2 <= 4:
            prob = _kolmogn_pomeranz(n, x)
            return sel(prob, 1.0 - prob)
        prob = 2 * _smirnov(n, x)
        return sel(1.0 - prob, prob)
    if not cdf:
        if nx2 >= 370.0:
            return 0.0
        if nx2 >= 2.2:
            return min(max(2 * _smirnov(n, x), 0.0), 1.0)
    if nx2 >= 18.0:
        cp = 1.0
    elif n <= 100000 and n * x**1.5 <= 1.4:
        cp = _kolmogn_dmtw(n, x)
    else:
        cp = _kolmogn_pelzgood(n, x)
    return sel(cp, 1.0 - cp)


class _KSTwo:
    @staticmethod
    def sf(x: float, n: float) -> float:
        return _kolmogn(int(n), float(x), cdf=False)

    @staticmethod
    def cdf(x: float, n: float) -> float:
        return _kolmogn(int(n), float(x), cdf=True)


kstwo = _KSTwo()


def _prob_outside_square(n: int, h: int) -> float:
    p = 0.0
    k = math.floor(n / h)
    while k >= 0:
        p1 = 1.0
        for j in range(h):
            p1 = (n - k * h - j) * p1 / (n + k * h + j + 1)
        p = p1 * (1.0 - p)
        k -= 1
    return 2 * p


def _outer_prob_inside(m: int, n: int, g: int, h: int) -> float:
    """P(D ≥ h / lcm) for two samples: lattice paths staying inside the band (SciPy's pythran kernel)."""
    if m < n:
        m, n = n, m
    mg, ng = m // g, n // g
    minj, maxj = 0, min(math.ceil(h / mg), n + 1)
    curlen = maxj - minj
    lena = min(2 * maxj + 2, n + 1)
    a = np.ones(lena)
    a[minj:maxj] = 0.0
    for i in range(1, m + 1):
        lastminj, lastlen = minj, curlen
        minj = max(math.floor((ng * i - h) / mg) + 1, 0)
        minj = min(minj, n)
        maxj = min(math.ceil((ng * i + h) / mg), n + 1)
        if maxj <= minj:
            return 1.0
        val = 0.0 if minj == 0 else 1.0
        for jj in range(maxj - minj):
            j = jj + minj
            val = (a[jj + minj - lastminj] * i + val * j) / (i + j)
            a[jj] = val
        curlen = maxj - minj
        if lastlen > curlen:
            a[maxj - minj : maxj - minj + (lastlen - curlen)] = 1
    return float(a[maxj - minj - 1])


def _paths_outside(m: int, n: int, g: int, h: int) -> float:
    if m < n:
        m, n = n, m
    mg, ng = m // g, n // g
    lxj = n + (mg - h) // mg
    xj = [(h + mg * j + ng - 1) // ng for j in range(lxj)]
    if lxj == 0:
        return float(math.comb(m + n, n))
    bb = np.zeros(lxj)
    bb[0] = 1
    for j in range(1, lxj):
        bj = float(math.comb(xj[j] + j, j))
        for i in range(j):
            bj -= float(math.comb(xj[j] - xj[i] + j - i, j - i)) * bb[i]
        bb[j] = bj
    return float(sum(bb[j] * float(math.comb((m - xj[j]) + (n - j), n - j)) for j in range(lxj)))


def ks_2samp(data1: Any, data2: Any, alternative: str = "two-sided", method: str = "auto") -> _Result:
    """Two-sample Kolmogorov–Smirnov test, as ``scipy.stats.ks_2samp`` (exact up to 10 000 per sample)."""
    d1 = np.sort(np.asarray(data1, dtype=np.float64))
    d2 = np.sort(np.asarray(data2, dtype=np.float64))
    n1, n2 = d1.shape[0], d2.shape[0]
    if min(n1, n2) == 0:
        raise ValueError("Data passed to ks_2samp must not be empty")
    allv = np.concatenate([d1, d2])
    cdf1 = np.searchsorted(d1, allv, side="right") / n1
    cdf2 = np.searchsorted(d2, allv, side="right") / n2
    cdd = cdf1 - cdf2
    min_s = min(max(-float(np.min(cdd)), 0.0), 1.0)
    max_s = float(np.max(cdd))
    if alternative == "less":
        d = min_s
    elif alternative == "two-sided":
        d = min_s if min_s > max_s else max_s
    else:
        d = max_s
    g = math.gcd(n1, n2)
    mode = method if method != "auto" else ("exact" if max(n1, n2) <= 10000 else "asymp")
    prob = math.nan
    if mode == "exact":
        lcm = (n1 // g) * n2
        h = round(d * lcm)
        d = h * 1.0 / lcm
        ok = True
        if h == 0:
            prob = 1.0
        else:
            try:
                with np.errstate(invalid="raise", over="raise"):
                    if alternative == "two-sided":
                        prob = _prob_outside_square(n1, h) if n1 == n2 else _outer_prob_inside(n1, n2, g, h)
                    elif n1 == n2:
                        jr = np.arange(h)
                        prob = float(np.prod((n1 - jr) / (n1 + jr + 1.0)))
                    else:
                        paths = _paths_outside(n1, n2, g, h)
                        bn = float(math.comb(n1 + n2, n1))
                        if paths > bn or math.isinf(bn):
                            ok = False
                        else:
                            prob = paths / bn
            except (FloatingPointError, OverflowError):
                ok = False
            if ok and not 0 <= prob <= 1:
                ok = False
        if not ok:
            mode = "asymp"
    if mode == "asymp":
        mm, nn = sorted([float(n1), float(n2)], reverse=True)
        en = mm * nn / (mm + nn)
        if alternative == "two-sided":
            prob = kstwo.sf(d, round(en))
        else:
            z = math.sqrt(en) * d
            prob = math.exp(-2 * z**2 - 2 * z * (mm + 2 * nn) / math.sqrt(mm * nn * (mm + nn)) / 3.0)
    return _Result(d, float(min(max(prob, 0.0), 1.0)))


# --------------------------------------------------------------------------- studentized range, non-central t

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


_TUKEY_NODES: Optional[tuple[NDArray[np.float64], ...]] = None


def _tukey_nodes() -> tuple[NDArray[np.float64], ...]:
    """Quadrature nodes on [−9, 9] (32-point Gauss–Legendre on panels of width 2), their weights × φ(z), Φ(z) and
    1 − Φ(z): fixed for every q and k, so computed once."""
    global _TUKEY_NODES
    if _TUKEY_NODES is None:
        edges = np.arange(-9.0, 9.0 + 0.5, 2.0)
        mid = (edges[:-1] + edges[1:]) / 2
        half = (edges[1:] - edges[:-1]) / 2
        z = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
        w = (half[:, None] * _GL_W[None, :]).ravel()
        wd = w * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        _TUKEY_NODES = (z, wd, np.asarray(sp.ndtr(z)), np.asarray(sp.norm_sf(z)))
    return _TUKEY_NODES


def _ptukey_inf(q: float, k: float) -> float:
    """CDF of the studentized range of k standard normals (infinite df):
    k ∫ φ(z) [Φ(z) − Φ(z − q)]^(k−1) dz. The integrand is at most φ(z), so z ∈ [−9, 9] holds all of it to
    rounding; 32-point Gauss–Legendre on width-2 panels is exact to about 1e-14 for this smooth integrand."""
    if q <= 0:
        return 0.0
    if math.isinf(q):
        return 1.0
    z, wd, cdf_z, sf_z = _tukey_nodes()
    upper = z > q / 2  # take the difference of upper tails where both CDFs are near 1
    diff = np.empty_like(z)
    diff[upper] = np.asarray(sp.norm_sf(z[upper] - q)) - sf_z[upper]
    diff[~upper] = cdf_z[~upper] - np.asarray(sp.ndtr(z[~upper] - q))
    val = k * float(np.sum(wd * np.power(np.maximum(diff, 0.0), k - 1)))
    return min(max(val, 0.0), 1.0)


def _ptukey_inf_many(qs: NDArray[np.float64], k: float) -> NDArray[np.float64]:
    """``_ptukey_inf`` for many q at once (one batch of normal-CDF evaluations); identical arithmetic."""
    z, wd, cdf_z, sf_z = _tukey_nodes()
    q = np.asarray(qs, dtype=np.float64).ravel()
    out = np.empty(q.size)
    regular = (q > 0) & np.isfinite(q)
    out[q <= 0] = 0.0
    out[np.isinf(q) & (q > 0)] = 1.0
    out[np.isnan(q)] = math.nan
    if regular.any():
        qq = q[regular][:, None]
        upper = z[None, :] > qq / 2
        shifted = z[None, :] - qq
        diff = np.empty(shifted.shape)
        diff[upper] = np.asarray(sp.norm_sf(shifted[upper])) - np.broadcast_to(sf_z, shifted.shape)[upper]
        diff[~upper] = np.broadcast_to(cdf_z, shifted.shape)[~upper] - np.asarray(sp.ndtr(shifted[~upper]))
        val = k * np.sum(wd[None, :] * np.power(np.maximum(diff, 0.0), k - 1), axis=1)
        out[regular] = np.clip(val, 0.0, 1.0)
    return out.reshape(np.shape(qs))


def _brentq(
    fn: Callable[[float], float],
    a: float,
    b: float,
    xtol: float = 2e-12,
    rtol: float = 8.881784197001252e-16,
    maxiter: int = 100,
) -> float:
    """Brent's root finder, a port of SciPy's C ``brentq`` (same steps, so the same root)."""
    xpre, xcur = a, b
    fpre, fcur = fn(xpre), fn(xcur)
    if fpre * fcur > 0:
        raise ValueError("f(a) and f(b) must have different signs")
    if fpre == 0:
        return xpre
    if fcur == 0:
        return xcur
    xblk = fblk = spre = scur = 0.0
    for _ in range(maxiter):
        if fpre != 0 and fcur != 0 and (fpre < 0) != (fcur < 0):
            xblk, fblk = xpre, fpre
            spre = scur = xcur - xpre
        if abs(fblk) < abs(fcur):
            xpre, xcur, xblk = xcur, xblk, xcur
            fpre, fcur, fblk = fcur, fblk, fcur
        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0 or abs(sbis) < delta:
            return xcur
        if abs(spre) > delta and abs(fcur) < abs(fpre):
            if xpre == xblk:
                stry = -fcur * (xcur - xpre) / (fcur - fpre)
            else:
                dpre = (fpre - fcur) / (xpre - xcur)
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta):
                spre, scur = scur, stry
            else:
                spre, scur = sbis, sbis
        else:
            spre, scur = sbis, sbis
        xpre, fpre = xcur, fcur
        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0 else -delta
        fcur = fn(xcur)
    raise RuntimeError("brentq did not converge")


class _StudentizedRange:
    """Studentized range distribution; only the infinite-df case (normal samples, known σ) is implemented."""

    @staticmethod
    def _check(df: float) -> None:
        if not math.isinf(df) and df < 100000:
            raise NotImplementedError("Only df=inf (or df >= 100000) is implemented.")

    def cdf(self, q: Any, k: float, df: float) -> Any:
        self._check(df)
        return _out(_ptukey_inf_many(np.asarray(q, dtype=np.float64), float(k)))

    def sf(self, q: Any, k: float, df: float) -> Any:
        self._check(df)
        return _out(np.clip(1.0 - _ptukey_inf_many(np.asarray(q, dtype=np.float64), float(k)), 0.0, 1.0))

    def ppf(self, p: Any, k: float, df: float) -> Any:
        self._check(df)

        def one(pr: float) -> float:
            if pr <= 0:
                return 0.0
            if pr >= 1:
                return math.inf
            hi = 1.0
            while _ptukey_inf(hi, k) < pr:
                hi *= 2
            return _brentq(lambda v: _ptukey_inf(v, k) - pr, 0.0, hi, xtol=1e-14)

        return _out(np.vectorize(one, otypes=[float])(p))


studentized_range = _StudentizedRange()


def _nct_cdf(x: float, df: float, nc: float) -> float:
    """Non-central t CDF: Φ(−δ) + ½ Σⱼ [pⱼ I_y(j + ½, ν/2) + qⱼ I_y(j + 1, ν/2)], y = x²/(x² + ν), with the
    Poisson weights pⱼ, qⱼ summed outward from their mode (Lenth 1989, AS 243; Benton & Krishnamoorthy 2003)."""
    if math.isnan(x) or math.isnan(df) or math.isnan(nc) or df <= 0:
        return math.nan
    if x < 0:
        return 1.0 - _nct_cdf(-x, df, -nc)
    if math.isinf(x):
        return 1.0
    lam = nc * nc / 2
    y = x * x / (x * x + df)
    yc = df / (x * x + df)
    base = float(sp.ndtr(-nc))
    if y == 0:  # x = 0: P(T <= 0) = Φ(−δ)
        return base
    j0 = int(lam)
    sgn = 1.0 if nc >= 0 else -1.0

    def term(j: int) -> float:
        lp = -lam + j * math.log(lam) - math.lgamma(j + 1) if lam > 0 else (0.0 if j == 0 else -math.inf)
        lq = (
            -lam + j * math.log(lam) - math.lgamma(j + 1.5) + math.log(abs(nc)) - 0.5 * math.log(2)
            if lam > 0
            else -math.inf
        )
        pj = math.exp(lp) if lp > -745 else 0.0
        qj = sgn * math.exp(lq) if lq > -745 else 0.0
        return pj * sp._betainc(j + 0.5, df / 2, y, yc) + qj * sp._betainc(j + 1.0, df / 2, y, yc)

    total = term(j0)
    j = j0 + 1
    while True:
        tj = term(j)
        total += tj
        if (abs(tj) <= 1e-17 * abs(total) and j > j0 + 5) or j > j0 + 100000:
            break
        j += 1
    j = j0 - 1
    while j >= 0:
        tj = term(j)
        total += tj
        if abs(tj) <= 1e-17 * abs(total) and j < j0 - 5:
            break
        j -= 1
    return min(max(base + 0.5 * total, 0.0), 1.0)


class _NCT:
    @staticmethod
    def cdf(x: Any, df: Any, nc: Any) -> Any:
        return _out(
            np.vectorize(lambda a, b, c: _nct_cdf(float(a), float(b), float(c)), otypes=[float])(x, df, nc)
        )

    @staticmethod
    def sf(x: Any, df: Any, nc: Any) -> Any:
        return _out(1.0 - np.asarray(_NCT.cdf(x, df, nc)))


nct = _NCT()


# --------------------------------------------------------------------------------------------- optimize


def brentq(
    fn: Callable[..., float],
    a: float,
    b: float,
    args: Sequence[Any] = (),
    xtol: float = 2e-12,
    rtol: float = 8.881784197001252e-16,
    maxiter: int = 100,
) -> float:
    """Root of ``fn`` in [a, b] (``scipy.optimize.brentq``)."""
    return _brentq(lambda v: float(fn(v, *args)), float(a), float(b), xtol, rtol, maxiter)


@dataclass(frozen=True)
class OptimizeResult:
    x: float
    fun: float
    success: bool
    nfev: int


def minimize_scalar_bounded(
    func: Callable[[float], float], bounds: tuple[float, float], xatol: float = 1e-5, maxiter: int = 500
) -> OptimizeResult:
    """Brent's bounded minimiser, a port of SciPy's ``_minimize_scalar_bounded`` (``method="bounded"``)."""
    x1, x2 = bounds
    sqrt_eps = math.sqrt(2.2e-16)
    golden_mean = 0.5 * (3.0 - math.sqrt(5.0))
    a, b = x1, x2
    fulc = a + golden_mean * (b - a)
    nfc, xf = fulc, fulc
    rat = e = 0.0
    x = xf
    fx = func(x)
    num = 1
    fu = math.inf
    ffulc = fnfc = fx
    xm = 0.5 * (a + b)
    tol1 = sqrt_eps * abs(xf) + xatol / 3.0
    tol2 = 2.0 * tol1
    while abs(xf - xm) > (tol2 - 0.5 * (b - a)):
        golden = 1
        if abs(e) > tol1:
            golden = 0
            r = (xf - nfc) * (fx - ffulc)
            q = (xf - fulc) * (fx - fnfc)
            p = (xf - fulc) * q - (xf - nfc) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            r = e
            e = rat
            if (abs(p) < abs(0.5 * q * r)) and (p > q * (a - xf)) and (p < q * (b - xf)):
                rat = (p + 0.0) / q
                x = xf + rat
                if ((x - a) < tol2) or ((b - x) < tol2):
                    si = np.sign(xm - xf) + ((xm - xf) == 0)
                    rat = tol1 * si
            else:
                golden = 1
        if golden:
            e = a - xf if xf >= xm else b - xf
            rat = golden_mean * e
        si = np.sign(rat) + (rat == 0)
        x = xf + si * max(abs(rat), tol1)
        fu = func(x)
        num += 1
        if fu <= fx:
            if x >= xf:
                a = xf
            else:
                b = xf
            fulc, ffulc = nfc, fnfc
            nfc, fnfc = xf, fx
            xf, fx = x, fu
        else:
            if x < xf:
                a = x
            else:
                b = x
            if (fu <= fnfc) or (nfc == xf):
                fulc, ffulc = nfc, fnfc
                nfc, fnfc = x, fu
            elif (fu <= ffulc) or (fulc == xf) or (fulc == nfc):  # noqa: SIM109 - as SciPy
                fulc, ffulc = x, fu
        xm = 0.5 * (a + b)
        tol1 = sqrt_eps * abs(xf) + xatol / 3.0
        tol2 = 2.0 * tol1
        if num >= maxiter:
            break
    return OptimizeResult(float(xf), float(fx), num < maxiter, num)
