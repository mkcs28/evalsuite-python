"""Special functions and probability distributions written from their formulas (no SciPy).

Everything here is checked against SciPy in ``tests/test_special.py`` to about 1e-13 relative error. The
building blocks are the standard library's ``math.erfc`` and ``math.lgamma`` (correctly rounded to within an
ulp or two); the incomplete beta and gamma functions use the Lentz continued fraction and the power series
(Numerical Recipes, 3rd ed., §6.2 and §6.4), and the inverses refine a starting guess with safeguarded
Halley / Newton steps until they stop moving.

Each public function takes scalars or arrays and returns a float for scalar input, else an array, as SciPy does.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = [
    "ndtr",
    "ndtri",
    "norm_cdf",
    "norm_sf",
    "norm_ppf",
    "norm_pdf",
    "gammaln",
    "gammainc",
    "gammaincc",
    "betainc",
    "betaincinv",
    "t_cdf",
    "t_sf",
    "t_ppf",
    "stdtr",
    "stdtrit",
    "chi2_sf",
    "chi2_cdf",
    "chi2_ppf",
    "chdtrc",
    "f_sf",
    "f_cdf",
    "f_ppf",
    "beta_ppf",
    "bdtr",
    "binom_cdf",
    "binom_sf",
    "binom_pmf",
]

_EPS = 2.220446049250313e-16
_TINY = 1e-300
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _vec(fn: Callable[..., float]) -> Callable[..., Any]:
    """Broadcast a scalar kernel over array arguments; scalars in, float out."""
    ufunc = np.frompyfunc(fn, fn.__code__.co_argcount, 1)

    def wrapped(*args: Any) -> Any:
        # Python numbers are the common case (one p-value, one quantile): skip NumPy entirely
        if all(type(a) is float or type(a) is int for a in args) or all(np.ndim(a) == 0 for a in args):
            return float(fn(*(float(a) for a in args)))
        return np.asarray(ufunc(*(np.asarray(a, dtype=np.float64) for a in args)), dtype=np.float64)

    wrapped.__name__ = fn.__name__.lstrip("_")
    wrapped.__doc__ = fn.__doc__
    return wrapped


# --------------------------------------------------------------------------------------------- normal


def _ndtr(x: float) -> float:
    """Standard normal CDF, Φ(x) = ½ erfc(−x/√2)."""
    if math.isnan(x):
        return math.nan
    return 0.5 * math.erfc(-x / _SQRT2)


_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549671010218338e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)


def _ndtri(p: float) -> float:
    """Inverse of Φ: Acklam's rational start, then Halley steps on the exact Φ."""
    if math.isnan(p) or p < 0 or p > 1:
        return math.nan
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / (
            (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1
        )
    elif p > 1 - lo:
        q = math.sqrt(-2 * math.log1p(-p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / (
            (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1
        )
    else:
        q = p - 0.5
        r = q * q
        x = (
            (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5])
            * q
            / (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1)
        )
    for _ in range(3):  # Halley on whichever tail keeps the error relative
        e = 0.5 * math.erfc(-x / _SQRT2) - p if p < 0.5 else (1 - p) - 0.5 * math.erfc(x / _SQRT2)
        u = e * _SQRT2PI * math.exp(x * x / 2)
        x = x - u / (1 + x * u / 2)
    return x


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT2PI


def _norm_sf(x: float) -> float:
    if math.isnan(x):
        return math.nan
    return 0.5 * math.erfc(x / _SQRT2)


_ERFC = np.frompyfunc(math.erfc, 1, 1)


def ndtr(x: Any) -> Any:
    """Standard normal CDF Φ(x); arrays go through ``math.erfc`` as a ufunc (same arithmetic as scalars)."""
    if type(x) is float or type(x) is int or np.ndim(x) == 0:
        return _ndtr(float(x))
    a = np.asarray(x, dtype=np.float64)
    return np.asarray(0.5 * _ERFC(-a / _SQRT2), dtype=np.float64)


def norm_sf(x: Any) -> Any:
    """Standard normal survival function 1 − Φ(x)."""
    if type(x) is float or type(x) is int or np.ndim(x) == 0:
        return _norm_sf(float(x))
    a = np.asarray(x, dtype=np.float64)
    return np.asarray(0.5 * _ERFC(a / _SQRT2), dtype=np.float64)


def norm_pdf(x: Any) -> Any:
    """Standard normal density."""
    if type(x) is float or type(x) is int or np.ndim(x) == 0:
        return _norm_pdf(float(x))
    a = np.asarray(x, dtype=np.float64)
    return np.asarray(np.exp(-0.5 * a * a) / _SQRT2PI, dtype=np.float64)


ndtri = _vec(_ndtri)
norm_cdf = ndtr
norm_ppf = ndtri


def _stirling_corr(z: float) -> float:
    """lnΓ(z) − [(z − ½) ln z − z + ½ ln 2π], for z ≥ 10 (asymptotic series, error < 1e-17)."""
    w = 1 / (z * z)
    return (
        1 / 12 - w * (1 / 360 - w * (1 / 1260 - w * (1 / 1680 - w * (1 / 1188 - w * (691 / 360360 - w / 156)))))
    ) / z


def _lgamma_diff(b: float, a: float) -> float:
    """lnΓ(b + a) − lnΓ(b) without the cancellation of two large lgammas (b ≥ 10)."""
    if b < 10:
        return math.lgamma(b + a) - math.lgamma(b)
    return (b - 0.5) * math.log1p(a / b) + a * math.log(b + a) - a + _stirling_corr(b + a) - _stirling_corr(b)


def _lbeta_neg(a: float, b: float) -> float:
    """lnΓ(a + b) − lnΓ(a) − lnΓ(b) = −ln B(a, b)."""
    big, small = (a, b) if a >= b else (b, a)
    return _lgamma_diff(big, small) - math.lgamma(small)


def _gammaln(x: float) -> float:
    return math.lgamma(x) if x > 0 else (math.inf if x == 0 or float(x).is_integer() else math.lgamma(x))


_gammaln_vec = _vec(_gammaln)
_LGAMMA_TABLE = np.array([math.inf])  # lnΓ(n) for n = 0, 1, 2, ... (exactly math.lgamma), grown on demand


def gammaln(x: Any) -> Any:
    """lnΓ(x). Arrays of whole numbers (factorials, as in exact tests) are read from a cached table of
    ``math.lgamma`` values, so they cost one lookup each."""
    if type(x) is float or type(x) is int or np.ndim(x) == 0:
        return _gammaln(float(x))
    a = np.asarray(x, dtype=np.float64)
    if a.size and np.all((a >= 1) & (a <= 1_000_000) & (a == np.floor(a))):
        global _LGAMMA_TABLE
        top = int(a.max())
        have = _LGAMMA_TABLE.size
        if top >= have:
            more = [math.lgamma(k) for k in range(have, max(top + 1, 2 * have))]
            _LGAMMA_TABLE = np.concatenate([_LGAMMA_TABLE, np.asarray(more, dtype=np.float64)])
        return _LGAMMA_TABLE[a.astype(np.int64)]
    return _gammaln_vec(a)


# ------------------------------------------------------------------------------------ incomplete gamma


def _gser(a: float, x: float) -> float:
    """P(a, x) by its power series (x < a + 1)."""
    ap, s = a, 1.0 / a
    d = s
    for _ in range(10000):
        ap += 1
        d *= x / ap
        s += d
        if abs(d) < abs(s) * _EPS:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gcf(a: float, x: float) -> float:
    """Q(a, x) by its continued fraction (x ≥ a + 1), modified Lentz."""
    b = x + 1 - a
    c = 1 / _TINY
    d = 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < _TINY:
            d = _TINY
        c = b + an / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < _EPS:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _gammainc(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x)."""
    if math.isnan(a) or math.isnan(x) or a < 0 or x < 0:
        return math.nan
    if a == 0:  # the limit, as SciPy
        return 1.0 if x > 0 else math.nan
    if x == 0:
        return 0.0
    if math.isinf(x):
        return 1.0
    return _gser(a, x) if x < a + 1 else 1 - _gcf(a, x)


def _gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x)."""
    if math.isnan(a) or math.isnan(x) or a < 0 or x < 0:
        return math.nan
    if a == 0:
        return 0.0 if x > 0 else math.nan
    if x == 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    return 1 - _gser(a, x) if x < a + 1 else _gcf(a, x)


gammainc = _vec(_gammainc)
gammaincc = _vec(_gammaincc)


def _chdtrc(k: float, x: float) -> float:
    """Chi-square survival function with k degrees of freedom (NaN for x < 0, as SciPy's ``chdtrc``)."""
    if x < 0:
        return math.nan
    return _gammaincc(k / 2, x / 2)


def _chi2_cdf(x: float, k: float) -> float:
    return 0.0 if x <= 0 else _gammainc(k / 2, x / 2)


def _chi2_sf(x: float, k: float) -> float:
    return 1.0 if x < 0 else _chdtrc(k, x)


def _chi2_ppf(p: float, k: float) -> float:
    """Quantile of chi-square: Wilson–Hilferty start, Newton on P with bisection fallback."""
    if math.isnan(p) or p < 0 or p > 1 or k <= 0:
        return math.nan
    if p == 0:
        return 0.0
    if p == 1:
        return math.inf
    z = _ndtri(p)
    h = 2 / (9 * k)
    x = max(k * (1 - h + z * math.sqrt(h)) ** 3, 1e-8)
    lo, hi = 0.0, math.inf
    a = k / 2
    for _ in range(200):
        f = _gammainc(a, x / 2) - p
        if f > 0:
            hi = x
        else:
            lo = x
        dens = math.exp((a - 1) * math.log(x / 2) - x / 2 - math.lgamma(a)) / 2
        nx = x - f / dens if dens > 0 else math.nan
        if not (lo < nx < hi) or math.isnan(nx):
            nx = (lo + hi) / 2 if math.isfinite(hi) else max(2 * x, 1.0)
        if abs(nx - x) <= 4 * _EPS * max(abs(nx), _TINY):
            return nx
        x = nx
    return x


chdtrc = _vec(_chdtrc)
chi2_cdf = _vec(_chi2_cdf)
chi2_sf = _vec(_chi2_sf)
chi2_ppf = _vec(_chi2_ppf)


# ------------------------------------------------------------------------------------- incomplete beta


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for I_x(a, b), modified Lentz (NR §6.4)."""
    qab, qap, qam = a + b, a + 1, a - 1
    c = 1.0
    d = 1 - qab * x / qap
    if -_TINY < d < _TINY:
        d = _TINY
    d = 1 / d
    h = d
    for m in range(1, 100000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if -_TINY < d < _TINY:
            d = _TINY
        c = 1 + aa / c
        if -_TINY < c < _TINY:
            c = _TINY
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if -_TINY < d < _TINY:
            d = _TINY
        c = 1 + aa / c
        if -_TINY < c < _TINY:
            c = _TINY
        d = 1 / d
        de = d * c
        h *= de
        if -_EPS < de - 1 < _EPS:
            break
    return h


def _bgrat(a: float, b: float, x: float, y: float) -> float:
    """I_x(a, b) for a much larger than b by the asymptotic expansion of DiDonato & Morris (ACM TOMS 18, 1992,
    Algorithm 708, routine BGRAT), where the continued fraction is badly conditioned (x near 1, a huge).
    Returns NaN when the expansion does not apply."""
    bm1 = (b - 0.5) - 0.5
    nu = a + 0.5 * bm1
    lnx = math.log(x) if y > 0.375 else math.log1p(-y)
    z = -nu * lnx
    if b * z == 0:
        return math.nan
    # r = e^(−z) z^b / Γ(b), and u = r · Γ(a + b) / (Γ(a) ν^b)
    log_r = -z + b * math.log(z) - math.lgamma(b)
    log_u = log_r + _lgamma_diff(a, b) - b * math.log(nu)
    if log_u < -745:
        return 0.0
    u = math.exp(log_u)
    q = _gammaincc(b, z)
    j = q / math.exp(log_r) if log_r > -700 else math.nan
    if not math.isfinite(j):
        return math.nan
    v = 0.25 / (nu * nu)
    t2 = 0.25 * lnx * lnx
    total = j
    t = 1.0
    cn = 1.0
    n2 = 0.0
    c = [0.0] * 31
    d = [0.0] * 31
    for n in range(1, 31):
        bp2n = b + n2
        j = (bp2n * (bp2n + 1.0) * j + (z + bp2n + 1.0) * t) * v
        n2 += 2.0
        t *= t2
        cn /= n2 * (n2 + 1.0)
        c[n] = cn
        acc = 0.0
        coef = b - n
        for i in range(1, n):
            acc += coef * c[i] * d[n - i]
            coef += b
        d[n] = bm1 * cn + acc / n
        dj = d[n] * j
        total += dj
        if total <= 0:
            return math.nan
        if abs(dj) <= _EPS * total:
            return u * total
    return math.nan


def _ibeta_parts(a: float, b: float, x: float, y: float) -> tuple[float, float]:
    """(I_x(a, b), 1 − I_x(a, b)) with y = 1 − x supplied exactly by the caller; each value keeps its digits."""
    lx = math.log1p(-y) if y < 0.5 else math.log(x)  # ln x and ln(1 − x) from whichever argument is exact
    ly = math.log1p(-x) if x < 0.5 else math.log(y)
    if x < (a + 1) / (a + b + 2):
        if a >= 1e4 and b <= 100:
            # a huge: this continued fraction (in x, near 1) loses about log10(a) digits; the asymptotic
            # expansion does not
            lo = _bgrat(a, b, x, y)
            if not math.isnan(lo) and 0 <= lo <= 1:  # NaN first: ordered comparisons with NaN raise FE_INVALID
                return lo, 1 - lo
        lo = math.exp(_lbeta_neg(a, b) + a * lx + b * ly) * _betacf(a, b, x) / a
        return lo, 1 - lo
    if b >= 1e4 and a <= 100:
        hi = _bgrat(b, a, y, x)
        if not math.isnan(hi) and 0 <= hi <= 1:
            return 1 - hi, hi
    hi = math.exp(_lbeta_neg(a, b) + a * lx + b * ly) * _betacf(b, a, y) / b
    return 1 - hi, hi


def _bad(a: float, b: float, x: float) -> bool:
    return math.isnan(a) or math.isnan(b) or math.isnan(x) or a <= 0 or b <= 0 or x < 0 or x > 1


def _betainc(a: float, b: float, x: float, y: float = math.nan) -> float:
    """Regularized incomplete beta I_x(a, b); pass ``y`` = 1 − x when it is known more exactly than 1 − x."""
    if _bad(a, b, x):
        return math.nan
    if math.isnan(y):
        y = 1 - x
    if x == 0:
        return 0.0
    if y == 0:
        return 1.0
    return _ibeta_parts(a, b, x, y)[0]


def _betaincc(a: float, b: float, x: float, y: float = math.nan) -> float:
    """1 − I_x(a, b), accurate when it is small."""
    if _bad(a, b, x):
        return math.nan
    if math.isnan(y):
        y = 1 - x
    if x == 0:
        return 1.0
    if y == 0:
        return 0.0
    return _ibeta_parts(a, b, x, y)[1]


def _ibeta_start(a: float, b: float, p: float) -> float:
    """Starting x for I_x(a, b) = p (Numerical Recipes, 3rd ed., §6.14 invbetai)."""
    if a >= 1 and b >= 1:
        pp = p if p < 0.5 else 1 - p
        t = math.sqrt(-2 * math.log(pp))
        x = (2.30753 + t * 0.27061) / (1 + t * (0.99229 + t * 0.04481)) - t
        if p < 0.5:
            x = -x
        al = (x * x - 3) / 6
        h = 2 / (1 / (2 * a - 1) + 1 / (2 * b - 1))
        w = x * math.sqrt(al + h) / h - (1 / (2 * b - 1) - 1 / (2 * a - 1)) * (al + 5 / 6 - 2 / (3 * h))
        return a / (a + b * math.exp(2 * w))
    lna, lnb = math.log(a / (a + b)), math.log(b / (a + b))
    t = math.exp(a * lna) / a
    u = math.exp(b * lnb) / b
    w = t + u
    return float((a * w * p) ** (1 / a)) if p < t / w else 1 - float((b * w * (1 - p)) ** (1 / b))


def _ibeta_solve(a: float, b: float, q: float, upper: bool) -> float:
    """x in (0, ½] solving I_x(a, b) = q (``upper`` False) or 1 − I_x(a, b) = q (``upper`` True), when the root
    is known to lie where x is the smaller of x and 1 − x. Halley steps inside a shrinking bracket."""
    lo, hi = 0.0, 1.0
    x = _ibeta_start(a, b, 1 - q if upper else q)
    x = min(max(x, 1e-300), 1 - 1e-16)
    lc = _lbeta_neg(a, b)
    a1, b1 = a - 1, b - 1
    sign = -1.0 if upper else 1.0  # d/dx of the function being solved has this sign
    for _ in range(400):
        if not lo < x < hi:
            x = 0.5 * (lo + hi)
            if x == 0:  # the root is below the smallest subnormal (tiny a): it rounds to zero
                return 0.0
        parts = _ibeta_parts(a, b, x, 1 - x)
        f = (parts[1] if upper else parts[0]) - q
        if f == 0:
            return x
        if (f > 0) == (sign > 0):
            hi = x
        else:
            lo = x
        if hi - lo <= 2 * _EPS * x:
            return x
        try:
            dens = math.exp(a1 * math.log(x) + b1 * math.log1p(-x) + lc)
        except OverflowError:  # a density past the float range (tiny a or b): bisect instead
            dens = math.inf
        if dens > 0 and math.isfinite(dens):
            u = sign * f / dens
            c = min(1.0, max(-1.0, u * (a1 / x - b1 / (1 - x))))
            step = u / (1 - 0.5 * c)
            nx = x - step
            if lo < nx < hi:
                # I itself carries rounding noise (about 1e-12 relative for parameters near 1e5), so a step of a
                # few dozen ulp means x is as exact as I allows; chasing smaller steps only bisects the noise
                if abs(step) <= 64 * _EPS * nx:
                    return nx
                x = nx
                continue
        x = 0.5 * (lo + hi)
    return x


def _ibeta_inv_pair(a: float, b: float, p: float, pc: float) -> tuple[float, float]:
    """(x, 1 − x) with I_x(a, b) = p, given p and pc = 1 − p each to full precision."""
    # which side of ½ the root lies on decides whether to solve for x or for 1 − x; the starting estimate says
    # so (near ½ both are equally exact), which saves evaluating I at ½
    if _ibeta_start(a, b, p) <= 0.5:  # x ≤ ½: solve for x on whichever of I and 1 − I is the smaller target
        x = _ibeta_solve(a, b, p, False) if p <= 0.5 else _ibeta_solve(a, b, pc, True)
        return x, 1 - x
    y = _ibeta_solve(b, a, pc, False) if pc <= 0.5 else _ibeta_solve(b, a, p, True)  # I_y(b, a) = 1 − p
    return 1 - y, y


def _betaincinv(a: float, b: float, p: float) -> float:
    """x with I_x(a, b) = p."""
    if _bad(a, b, p):
        return math.nan
    if p == 0:
        return 0.0
    if p == 1:
        return 1.0
    return _ibeta_inv_pair(a, b, p, 1 - p)[0]


def _betainc_public(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    return _betainc(a, b, x)


betainc = _vec(_betainc_public)
betaincinv = _vec(_betaincinv)


# ------------------------------------------------------------------------------------- t, F, beta, binom


def _t_sf(t: float, df: float) -> float:
    if math.isnan(t) or math.isnan(df) or df <= 0:
        return math.nan
    if math.isinf(df):
        return _norm_sf(t)
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    t2 = t * t
    tail = 0.5 * _betainc(df / 2, 0.5, df / (df + t2), t2 / (df + t2))
    return tail if t > 0 else 1 - tail


def _t_cdf(t: float, df: float) -> float:
    if math.isnan(t) or math.isnan(df) or df <= 0:
        return math.nan
    return _t_sf(-t, df)


def _stdtr(df: float, t: float) -> float:
    return _t_cdf(t, df)


def _hill_t(p2: float, n: float) -> float:
    """|t| with two-tailed probability p2 for n >= 1 degrees of freedom: Hill's approximation (Comm. ACM 13,
    1970, Algorithm 396), good to about 1e-8; refined to full precision by the caller."""
    if n == 1:
        return math.cos(p2 * math.pi / 2) / math.sin(p2 * math.pi / 2)
    if n == 2:
        return math.sqrt(2 / (p2 * (2 - p2)) - 2)
    a = 1 / (n - 0.5)
    b = 48 / (a * a)
    c = ((20700 * a / b - 98) * a - 16) * a + 96.36
    d = ((94.5 / (b + c) - 3) / b + 1) * math.sqrt(a * math.pi / 2) * n
    x = d * p2
    y = x ** (2 / n)
    if y > 0.05 + a:
        x = _ndtri(0.5 * p2)
        y = x * x
        if n < 5:
            c += 0.3 * (n - 4.5) * (x + 0.6)
        c = (((0.05 * d * x - 5) * x - 7) * x - 2) * x + b + c
        y = (((((0.4 * y + 6.3) * y + 36) * y + 94.5) / c - y - 3) / b + 1) * x
        y = math.expm1(a * y * y)
    else:
        y = ((1 / (((n + 6) / (n * y) - 0.089 * d - 0.822) * (n + 2) * 3) + 0.5 / (n + 4)) * y - 1) * (n + 1) / (
            n + 2
        ) + 1 / y
    return math.sqrt(n * y)


def _t_ppf_fast(q: float, df: float) -> float:
    """Upper-tail t quantile (q <= ½) from Hill's start and Halley steps on the exact tail; NaN if it does not
    settle (the caller then solves through the incomplete beta inverse)."""
    try:
        t = _hill_t(2 * q, df)
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan
    if not (math.isfinite(t) and t > 0):
        return math.nan
    # log of the density's constant without cancelling two large lgammas
    lc = _lgamma_diff(df / 2, 0.5) - 0.5 * math.log(df * math.pi)
    for _ in range(6):
        dens = math.exp(lc - (df + 1) / 2 * math.log1p(t * t / df))
        if math.isnan(dens) or dens <= 0:
            return math.nan
        u = (_t_sf(t, df) - q) / dens  # Newton step for sf(t) = q (sf decreases: t grows when sf > q)
        h = u * (df + 1) * t / (df + t * t)  # Halley: f = sf − q, f' = −pdf, f'' = pdf (df + 1) t / (df + t²)
        step = u / (1 - 0.5 * h) if abs(h) < 1 else u
        nt = t + step
        if not (math.isfinite(nt) and nt > 0):
            return math.nan
        t = nt
        if abs(step) <= 1e-7 * t:  # cubic convergence: the remaining error is far below rounding
            return t
    return math.nan


def _t_ppf(p: float, df: float) -> float:
    if math.isnan(p) or math.isnan(df) or p < 0 or p > 1 or df <= 0:
        return math.nan
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    if p == 0.5:
        return 0.0
    if math.isinf(df):
        return _ndtri(p)
    q = p if p < 0.5 else 1 - p  # one tail, exact
    if 1 <= df < math.inf and 1e-12 <= q < 0.25:  # usual tails (CIs, tests); centre and far tails: beta inverse
        t = _t_ppf_fast(q, df)
        if t == t:  # not NaN
            return -t if p < 0.5 else t
    w, z = _ibeta_inv_pair(df / 2, 0.5, 2 * q, 1 - 2 * q)  # w = df / (df + t²), z = t² / (df + t²)
    t = math.sqrt(df * z / w) if w > 0 else math.inf
    return -t if p < 0.5 else t


def _stdtrit(df: float, p: float) -> float:
    return _t_ppf(p, df)


t_sf = _vec(_t_sf)
t_cdf = _vec(_t_cdf)
t_ppf = _vec(_t_ppf)
stdtr = _vec(_stdtr)
stdtrit = _vec(_stdtrit)


def _f_sf(x: float, d1: float, d2: float) -> float:
    if math.isnan(x) or d1 <= 0 or d2 <= 0:
        return math.nan
    if x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    return _betainc(d2 / 2, d1 / 2, d2 / (d2 + d1 * x), d1 * x / (d2 + d1 * x))


def _f_cdf(x: float, d1: float, d2: float) -> float:
    if math.isnan(x) or d1 <= 0 or d2 <= 0:
        return math.nan
    if x <= 0:
        return 0.0
    if math.isinf(x):
        return 1.0
    return _betainc(d1 / 2, d2 / 2, d1 * x / (d1 * x + d2), d2 / (d1 * x + d2))


def _f_ppf(p: float, d1: float, d2: float) -> float:
    if math.isnan(p) or p < 0 or p > 1 or d1 <= 0 or d2 <= 0:
        return math.nan
    if p == 0:
        return 0.0
    if p == 1:
        return math.inf
    x, y = _ibeta_inv_pair(d1 / 2, d2 / 2, p, 1 - p)
    return d2 * x / (d1 * y) if y > 0 else math.inf


f_sf = _vec(_f_sf)
f_cdf = _vec(_f_cdf)
f_ppf = _vec(_f_ppf)


def _beta_ppf(p: float, a: float, b: float) -> float:
    return _betaincinv(a, b, p)


beta_ppf = _vec(_beta_ppf)


def _bdtr(k: float, n: float, p: float) -> float:
    """P(X ≤ k) for X ~ Binomial(n, p)."""
    if math.isnan(k) or math.isnan(n) or math.isnan(p) or p < 0 or p > 1 or n < 0:
        return math.nan
    k = math.floor(k)
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0:
        return 1.0
    if p == 1:
        return 0.0
    return _betaincc(k + 1, n - k, p)


def _binom_cdf(k: float, n: float, p: float) -> float:
    return _bdtr(k, n, p)


def _binom_sf(k: float, n: float, p: float) -> float:
    if math.isnan(k) or math.isnan(n) or math.isnan(p) or p < 0 or p > 1 or n < 0:
        return math.nan
    k = math.floor(k)
    if k < 0:
        return 1.0
    if k >= n:
        return 0.0
    if p == 0:
        return 0.0
    if p == 1:
        return 1.0
    return _betainc(k + 1, n - k, p)


def _binom_pmf(k: float, n: float, p: float) -> float:
    if k < 0 or k > n or k != math.floor(k):
        return 0.0
    if p == 0:
        return 1.0 if k == 0 else 0.0
    if p == 1:
        return 1.0 if k == n else 0.0
    lc = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(lc + k * math.log(p) + (n - k) * math.log1p(-p))


bdtr = _vec(_bdtr)
binom_cdf = _vec(_binom_cdf)
binom_sf = _vec(_binom_sf)
binom_pmf = _vec(_binom_pmf)


def _use_core() -> None:
    """Route the incomplete beta function's core (``_ibeta_parts``) through the compiled port when it is loaded:
    the same operations in the same order (checked bit for bit in the test suite), without the interpreter's
    overhead per continued-fraction step. Every t, F and beta probability above goes through it."""
    global _ibeta_parts
    try:
        from ._native import core
    except ImportError:  # pragma: no cover - the package always ships _native
        return
    if core is None or not hasattr(core, "ibeta_parts"):
        return
    native = core.ibeta_parts

    def _ibeta_parts_native(a: float, b: float, x: float, y: float) -> tuple[float, float]:
        return native(float(a), float(b), float(x), float(y))  # type: ignore[no-any-return]

    _ibeta_parts = _ibeta_parts_native


_ibeta_parts_python = _ibeta_parts
_use_core()
