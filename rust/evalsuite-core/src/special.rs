//! The inverse regularized incomplete beta function and the Clopper–Pearson interval, operation for operation as
//! EvalSuite's Python reference (`_special.py`: `_betaincinv` and the routines it calls), so both give the same
//! bits. `lgamma` is CPython's `math.lgamma` (its Lanczos approximation, `m_lgamma` in `mathmodule.c`); `ln`,
//! `exp`, `ln_1p` and `powf` call the platform C library, as CPython's `math` module does.
//!
//! Python's `min` / `max` keep their first argument when a comparison is false (so NaN passes through); the
//! helpers `py_min` / `py_max` do the same.

const EPS: f64 = 2.220446049250313e-16;
const TINY: f64 = 1e-300;

#[allow(clippy::excessive_precision)]
const LANCZOS_G: f64 = 6.024680040776729583740234375;
#[allow(clippy::excessive_precision)]
const LANCZOS_NUM: [f64; 13] = [
    23531376880.410759688572007674451636754734846804940,
    42919803642.649098768957899047001988850926355848959,
    35711959237.355668049440185451547166705960488635843,
    17921034426.037209699919755754458931112671403265390,
    6039542586.3520280050642916443072979210699388420708,
    1439720407.3117216736632230727949123939715485786772,
    248874557.86205415651146038641322942321632125127801,
    31426415.585400194380614231628318205362874684987640,
    2876370.6289353724412254090516208496135991145378768,
    186056.26539522349504029498971604569928220784236328,
    8071.6720023658162106380029022722506138218516325024,
    210.82427775157934587250973392071336271166969580291,
    2.5066282746310002701649081771338373386264310793408,
];
const LANCZOS_DEN: [f64; 13] = [
    0.0,
    39916800.0,
    120543840.0,
    150917976.0,
    105258076.0,
    45995730.0,
    13339535.0,
    2637558.0,
    357423.0,
    32670.0,
    1925.0,
    66.0,
    1.0,
];

fn lanczos_sum(x: f64) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    if x < 5.0 {
        for i in (0..13).rev() {
            num = num * x + LANCZOS_NUM[i];
            den = den * x + LANCZOS_DEN[i];
        }
    } else {
        for i in 0..13 {
            num = num / x + LANCZOS_NUM[i];
            den = den / x + LANCZOS_DEN[i];
        }
    }
    num / den
}

/// CPython's `math.lgamma` for positive arguments (NaN for x ≤ 0 or NaN, which the callers never pass).
pub fn lgamma(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == x.floor() && x <= 2.0 {
        return if x <= 0.0 { f64::INFINITY } else { 0.0 };
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x < 1e-20 {
        return -x.ln();
    }
    let mut r = lanczos_sum(x).ln() - LANCZOS_G;
    r += (x - 0.5) * ((x + LANCZOS_G - 0.5).ln() - 1.0);
    r
}

/// CPython's `math.log1p` (zero returned as is, keeping its sign).
fn log1p(x: f64) -> f64 {
    if x == 0.0 {
        x
    } else {
        x.ln_1p()
    }
}

fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

fn stirling_corr(z: f64) -> f64 {
    let w = 1.0 / (z * z);
    (1.0 / 12.0
        - w * (1.0 / 360.0
            - w * (1.0 / 1260.0
                - w * (1.0 / 1680.0 - w * (1.0 / 1188.0 - w * (691.0 / 360360.0 - w / 156.0))))))
        / z
}

fn lgamma_diff(b: f64, a: f64) -> f64 {
    if b < 10.0 {
        return lgamma(b + a) - lgamma(b);
    }
    (b - 0.5) * log1p(a / b) + a * (b + a).ln() - a + stirling_corr(b + a) - stirling_corr(b)
}

fn lbeta_neg(a: f64, b: f64) -> f64 {
    let (big, small) = if a >= b { (a, b) } else { (b, a) };
    lgamma_diff(big, small) - lgamma(small)
}

fn gser(a: f64, x: f64) -> f64 {
    let mut ap = a;
    let mut s = 1.0 / a;
    let mut d = s;
    for _ in 0..10000 {
        ap += 1.0;
        d *= x / ap;
        s += d;
        if d.abs() < s.abs() * EPS {
            break;
        }
    }
    s * (-x + a * x.ln() - lgamma(a)).exp()
}

fn gcf(a: f64, x: f64) -> f64 {
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..10000 {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let de = d * c;
        h *= de;
        if (de - 1.0).abs() < EPS {
            break;
        }
    }
    (-x + a * x.ln() - lgamma(a)).exp() * h
}

fn gammaincc(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 {
        return if x > 0.0 { 0.0 } else { f64::NAN };
    }
    if x == 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x < a + 1.0 {
        1.0 - gser(a, x)
    } else {
        gcf(a, x)
    }
}

fn tiny(v: f64) -> f64 {
    if -TINY < v && v < TINY {
        TINY
    } else {
        v
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0f64;
    let mut d = tiny(1.0 - qab * x / qap);
    d = 1.0 / d;
    let mut h = d;
    for m in 1..100000 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let mut aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = tiny(1.0 + aa * d);
        c = tiny(1.0 + aa / c);
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = tiny(1.0 + aa * d);
        c = tiny(1.0 + aa / c);
        d = 1.0 / d;
        let de = d * c;
        h *= de;
        if -EPS < de - 1.0 && de - 1.0 < EPS {
            break;
        }
    }
    h
}

fn bgrat(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let bm1 = (b - 0.5) - 0.5;
    let nu = a + 0.5 * bm1;
    let lnx = if y > 0.375 { x.ln() } else { log1p(-y) };
    let z = -nu * lnx;
    if b * z == 0.0 {
        return f64::NAN;
    }
    let log_r = -z + b * z.ln() - lgamma(b);
    let log_u = log_r + lgamma_diff(a, b) - b * nu.ln();
    if log_u < -745.0 {
        return 0.0;
    }
    let u = log_u.exp();
    let q = gammaincc(b, z);
    let mut j = if log_r > -700.0 {
        q / log_r.exp()
    } else {
        f64::NAN
    };
    if !j.is_finite() {
        return f64::NAN;
    }
    let v = 0.25 / (nu * nu);
    let t2 = 0.25 * lnx * lnx;
    let mut total = j;
    let mut t = 1.0f64;
    let mut cn = 1.0f64;
    let mut n2 = 0.0f64;
    let mut c = [0.0f64; 31];
    let mut d = [0.0f64; 31];
    for n in 1..31usize {
        let bp2n = b + n2;
        j = (bp2n * (bp2n + 1.0) * j + (z + bp2n + 1.0) * t) * v;
        n2 += 2.0;
        t *= t2;
        cn /= n2 * (n2 + 1.0);
        c[n] = cn;
        let mut acc = 0.0f64;
        let mut coef = b - n as f64;
        for i in 1..n {
            acc += coef * c[i] * d[n - i];
            coef += b;
        }
        d[n] = bm1 * cn + acc / n as f64;
        let dj = d[n] * j;
        total += dj;
        if total <= 0.0 {
            return f64::NAN;
        }
        if dj.abs() <= EPS * total {
            return u * total;
        }
    }
    f64::NAN
}

pub fn ibeta_parts(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    let lx = if y < 0.5 { log1p(-y) } else { x.ln() };
    let ly = if x < 0.5 { log1p(-x) } else { y.ln() };
    if x < (a + 1.0) / (a + b + 2.0) {
        if a >= 1e4 && b <= 100.0 {
            let lo = bgrat(a, b, x, y);
            if !lo.is_nan() && (0.0..=1.0).contains(&lo) {
                return (lo, 1.0 - lo);
            }
        }
        let lo = (lbeta_neg(a, b) + a * lx + b * ly).exp() * betacf(a, b, x) / a;
        return (lo, 1.0 - lo);
    }
    if b >= 1e4 && a <= 100.0 {
        let hi = bgrat(b, a, y, x);
        if !hi.is_nan() && (0.0..=1.0).contains(&hi) {
            return (1.0 - hi, hi);
        }
    }
    let hi = (lbeta_neg(a, b) + a * lx + b * ly).exp() * betacf(b, a, y) / b;
    (1.0 - hi, hi)
}

fn ibeta_start(a: f64, b: f64, p: f64) -> f64 {
    if a >= 1.0 && b >= 1.0 {
        let pp = if p < 0.5 { p } else { 1.0 - p };
        let t = (-2.0 * pp.ln()).sqrt();
        let mut x = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if p < 0.5 {
            x = -x;
        }
        let al = (x * x - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = x * (al + h).sqrt() / h
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        return a / (a + b * (2.0 * w).exp());
    }
    let (lna, lnb) = ((a / (a + b)).ln(), (b / (a + b)).ln());
    let t = (a * lna).exp() / a;
    let u = (b * lnb).exp() / b;
    let w = t + u;
    if p < t / w {
        (a * w * p).powf(1.0 / a)
    } else {
        1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
    }
}

fn ibeta_solve(a: f64, b: f64, q: f64, upper: bool) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    let mut x = ibeta_start(a, b, if upper { 1.0 - q } else { q });
    x = py_min(py_max(x, 1e-300), 1.0 - 1e-16);
    let lc = lbeta_neg(a, b);
    let (a1, b1) = (a - 1.0, b - 1.0);
    let sign = if upper { -1.0 } else { 1.0 };
    for _ in 0..400 {
        if !(lo < x && x < hi) {
            x = 0.5 * (lo + hi);
            if x == 0.0 {
                return 0.0;
            }
        }
        let parts = ibeta_parts(a, b, x, 1.0 - x);
        let f = (if upper { parts.1 } else { parts.0 }) - q;
        if f == 0.0 {
            return x;
        }
        if (f > 0.0) == (sign > 0.0) {
            hi = x;
        } else {
            lo = x;
        }
        if hi - lo <= 2.0 * EPS * x {
            return x;
        }
        let dens = (a1 * x.ln() + b1 * log1p(-x) + lc).exp();
        if dens > 0.0 && dens.is_finite() {
            let u = sign * f / dens;
            let c = py_min(1.0, py_max(-1.0, u * (a1 / x - b1 / (1.0 - x))));
            let step = u / (1.0 - 0.5 * c);
            let nx = x - step;
            if lo < nx && nx < hi {
                if step.abs() <= 64.0 * EPS * nx {
                    return nx;
                }
                x = nx;
                continue;
            }
        }
        x = 0.5 * (lo + hi);
    }
    x
}

fn ibeta_inv_pair(a: f64, b: f64, p: f64, pc: f64) -> (f64, f64) {
    if ibeta_start(a, b, p) <= 0.5 {
        let x = if p <= 0.5 {
            ibeta_solve(a, b, p, false)
        } else {
            ibeta_solve(a, b, pc, true)
        };
        return (x, 1.0 - x);
    }
    let y = if pc <= 0.5 {
        ibeta_solve(b, a, pc, false)
    } else {
        ibeta_solve(b, a, p, true)
    };
    (1.0 - y, y)
}

/// x with I_x(a, b) = p (NaN outside the domain), as `_special._betaincinv`.
pub fn betaincinv(a: f64, b: f64, p: f64) -> f64 {
    if a.is_nan() || b.is_nan() || p.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return 1.0;
    }
    ibeta_inv_pair(a, b, p, 1.0 - p).0
}

/// Clopper–Pearson bounds for `k` successes in `n` trials at error rate `alpha`: the α/2 and 1 − α/2 beta
/// quantiles, 0 and 1 at the edges.
pub fn clopper_pearson(k: u64, n: u64, alpha: f64) -> (f64, f64) {
    let (kf, nf) = (k as f64, n as f64);
    let low = if k == 0 {
        0.0
    } else {
        betaincinv(kf, nf - kf + 1.0, alpha / 2.0)
    };
    let high = if k == n {
        1.0
    } else {
        betaincinv(kf + 1.0, nf - kf, 1.0 - alpha / 2.0)
    };
    (low, high)
}

const LANES: usize = 8;

/// Comparators (i, j), i < j, of Batcher's odd–even merge sort on the next power of two ≥ m, keeping only those
/// with j < m: every comparator puts the smaller value at the lower index, so padding with +∞ above m never
/// moves and comparators touching it can be dropped.
fn batcher_pairs(m: usize) -> Vec<(usize, usize)> {
    let n = m.next_power_of_two();
    let mut out = Vec::new();
    let mut p = 1;
    while p < n {
        let mut k = p;
        while k >= 1 {
            let mut j = k % p;
            while j + k < n {
                for i in 0..k.min(n - j - k) {
                    let (x, y) = (i + j, i + j + k);
                    if x / (2 * p) == y / (2 * p) && y < m {
                        out.push((x, y));
                    }
                }
                j += 2 * k;
            }
            k /= 2;
        }
        p *= 2;
    }
    out
}

/// Sort up to `LANES` rows at once with the comparator network `pairs` (`a[i][r]` is element i of row r); each
/// comparator is a lane-wise min / max, which the compiler turns into vector instructions. Finite values only;
/// equal values are interchangeable (±0 give the same products and sums).
fn sort_rows_net(
    rows: &[&[f64]],
    m: usize,
    pairs: &[(usize, usize)],
    a: &mut [[f64; LANES]],
    out: &mut [f64],
) {
    for (r, row) in rows.iter().enumerate() {
        for (i, &x) in row.iter().enumerate() {
            a[i][r] = x;
        }
    }
    for &(i, l) in pairs {
        let (x, y) = (a[i], a[l]);
        let mut lo = [0.0f64; LANES];
        let mut hi = [0.0f64; LANES];
        for r in 0..LANES {
            let c = x[r] < y[r];
            lo[r] = if c { x[r] } else { y[r] };
            hi[r] = if c { y[r] } else { x[r] };
        }
        a[i] = lo;
        a[l] = hi;
    }
    for r in 0..rows.len() {
        for i in 0..m {
            out[r * m + i] = a[i][r];
        }
    }
}

/// The pruned networks for every width up to `NET_MAX`, built once.
fn network_for(m: usize) -> &'static Vec<(usize, usize)> {
    use std::sync::OnceLock;
    static NETS: OnceLock<Vec<Vec<(usize, usize)>>> = OnceLock::new();
    &NETS.get_or_init(|| (0..=NET_MAX).map(batcher_pairs).collect())[m]
}

/// Rows of at most this many members are sorted by the network here; wider ones are sorted by the caller.
pub const NET_MAX: usize = 64;

fn crps_rows(
    e: &[f64],
    pre: &[f64],
    y: &[f64],
    m: usize,
    weights: &[f64],
    scale: f64,
    out: &mut [f64],
) {
    use crate::curve::np_sum;
    let mf = m as f64;
    let mut buf = vec![0.0f64; m];
    let mut sorted = vec![0.0f64; m * LANES];
    let network = pre.is_empty() && m <= NET_MAX;
    let pairs: &[(usize, usize)] = if network { &network_for(m)[..] } else { &[] };
    let mut lanes = vec![[0.0f64; LANES]; if network { m } else { 0 }];
    for (c, ochunk) in out.chunks_mut(LANES).enumerate() {
        let first = c * LANES;
        let rows: Vec<&[f64]> = (0..ochunk.len())
            .map(|j| &e[(first + j) * m..(first + j + 1) * m])
            .collect();
        if pre.is_empty() {
            if m <= NET_MAX {
                sort_rows_net(&rows, m, pairs, &mut lanes, &mut sorted);
            } else {
                for (r, row) in rows.iter().enumerate() {
                    let dst = &mut sorted[r * m..(r + 1) * m];
                    dst.copy_from_slice(row);
                    dst.sort_unstable_by(f64::total_cmp);
                }
            }
        } else {
            let k = ochunk.len() * m;
            sorted[..k].copy_from_slice(&pre[first * m..first * m + k]);
        }
        for (j, o) in ochunk.iter_mut().enumerate() {
            let yi = y[first + j];
            for (b, &x) in buf.iter_mut().zip(rows[j]) {
                *b = (x - yi).abs();
            }
            let term1 = np_sum(&buf) / mf;
            for ((b, &s), &w) in buf.iter_mut().zip(&sorted[j * m..(j + 1) * m]).zip(weights) {
                *b = w * s;
            }
            *o = term1 - 0.5 * (scale * np_sum(&buf));
        }
    }
}

/// Per-row empirical CRPS of an `n × m` row-major ensemble (finite): E|X − y| − ½E|X − X'|, with NumPy's
/// summation order (`forecasting.crps`): `mean(|e − y|)` and `(2/m²) Σ (2i − m − 1) x_(i)` over the sorted row.
/// `sorted` is the row-sorted ensemble when the caller has it (NumPy's vectorised sort is fastest for wide
/// rows), or empty to sort here. Rows are independent, so large ensembles are split across threads (the result
/// does not depend on it).
pub fn crps_ensemble(y: &[f64], e: &[f64], sorted: &[f64], m: usize) -> Vec<f64> {
    use rayon::prelude::*;
    let mf = m as f64;
    let scale = 2.0 / (mf * mf);
    let weights: Vec<f64> = (1..=m)
        .map(|i| (2 * i as i64 - m as i64 - 1) as f64)
        .collect();
    let mut out = vec![0.0f64; y.len()];
    let rows_per_task = ((1usize << 13).div_ceil(m).max(1)).div_ceil(LANES) * LANES;
    if y.len() > rows_per_task {
        out.par_chunks_mut(rows_per_task)
            .enumerate()
            .for_each(|(k, chunk)| {
                let r0 = k * rows_per_task;
                let r1 = r0 + chunk.len();
                let pre = if sorted.is_empty() {
                    sorted
                } else {
                    &sorted[r0 * m..r1 * m]
                };
                crps_rows(
                    &e[r0 * m..r1 * m],
                    pre,
                    &y[r0..r1],
                    m,
                    &weights,
                    scale,
                    chunk,
                );
            });
    } else {
        crps_rows(e, sorted, y, m, &weights, scale, &mut out);
    }
    out
}
