//! Ranks (SciPy's `rankdata`) by a stable LSD radix sort: the same order as NumPy's stable sort, so every tie
//! method gives the same values as EvalSuite's Python `_stats._rank1`, in O(n) instead of O(n log n).

/// Order-preserving key of a float (−0 and +0 share a key, as they compare equal). Callers exclude NaN.
#[inline]
fn f64_key(x: f64) -> u64 {
    let b = if x == 0.0 { 0u64 } else { x.to_bits() };
    if b >> 63 == 1 {
        !b
    } else {
        b | (1 << 63)
    }
}

/// (key, index) pairs sorted by (key, index): ascending keys, ties in input order (what a stable sort gives).
/// One counting pass spreads the pairs over up to 2¹⁶ buckets by their leading bits (above the smallest key);
/// each bucket is then small enough to sort in cache, and buckets are sorted in parallel.
fn stable_sorted(keys: &[u64]) -> Vec<(u64, u32)> {
    use rayon::prelude::*;
    let n = keys.len();
    let (lo, hi) = keys
        .iter()
        .fold((u64::MAX, 0u64), |(a, b), &k| (a.min(k), b.max(k)));
    let span = hi.wrapping_sub(lo);
    let bits = 64 - span.leading_zeros();
    let shift = bits.saturating_sub(16);
    let nb = ((span >> shift) as usize) + 1;
    let mut count = vec![0usize; nb + 1];
    for &k in keys {
        count[((k - lo) >> shift) as usize + 1] += 1;
    }
    for i in 1..=nb {
        count[i] += count[i - 1];
    }
    let bounds = count.clone();
    let mut out = vec![(0u64, 0u32); n];
    for (i, &k) in keys.iter().enumerate() {
        let d = ((k - lo) >> shift) as usize;
        out[count[d]] = (k, i as u32);
        count[d] += 1;
    }
    // split `out` into its buckets and sort each one
    let mut parts: Vec<&mut [(u64, u32)]> = Vec::with_capacity(nb);
    let mut rest: &mut [(u64, u32)] = &mut out;
    for w in bounds.windows(2) {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(w[1] - w[0]);
        if head.len() > 1 {
            parts.push(head);
        }
        rest = tail;
    }
    if n > 1 << 15 {
        parts.par_iter_mut().for_each(|p| p.sort_unstable());
    } else {
        parts.iter_mut().for_each(|p| p.sort_unstable());
    }
    out
}

/// Tie handling, as SciPy's `rankdata`.
#[derive(Clone, Copy)]
pub enum Method {
    Average,
    Min,
    Max,
    Dense,
    Ordinal,
}

fn ranks_from_keys(keys: &[u64], method: Method) -> Vec<f64> {
    let n = keys.len();
    let sorted = stable_sorted(keys);
    let mut out = vec![0.0f64; n];
    if let Method::Ordinal = method {
        for (r, &(_, i)) in sorted.iter().enumerate() {
            out[i as usize] = (r + 1) as f64;
        }
        return out;
    }
    let mut start = 0usize;
    let mut dense = 0usize;
    while start < n {
        let k = sorted[start].0;
        let mut end = start + 1;
        while end < n && sorted[end].0 == k {
            end += 1;
        }
        dense += 1;
        let v = match method {
            Method::Average => (start + end + 1) as f64 / 2.0,
            Method::Min => (start + 1) as f64,
            Method::Max => end as f64,
            Method::Dense => dense as f64,
            Method::Ordinal => unreachable!(),
        };
        for &(_, i) in &sorted[start..end] {
            out[i as usize] = v;
        }
        start = end;
    }
    out
}

/// Ranks of finite or infinite floats (no NaN).
pub fn rank_f64(x: &[f64], method: Method) -> Vec<f64> {
    let keys: Vec<u64> = x.iter().map(|&v| f64_key(v)).collect();
    ranks_from_keys(&keys, method)
}

/// Ranks of integers.
pub fn rank_i64(x: &[i64], method: Method) -> Vec<f64> {
    let keys: Vec<u64> = x.iter().map(|&v| (v as u64) ^ (1 << 63)).collect();
    ranks_from_keys(&keys, method)
}

/// For thresholds `ts` sorted ascending (k of them): how many observations, and how many positives (`y` is
/// 0 / 1), fall in each of the k + 1 buckets "exactly j thresholds are ≤ risk" (j = 0..=k). Whole-number
/// counts, so suffix sums of them equal any order of summation. Rows are split across threads.
pub fn threshold_buckets(p: &[f64], y: &[f64], ts: &[f64]) -> (Vec<u64>, Vec<u64>) {
    use rayon::prelude::*;
    let k = ts.len();
    let count = |ps: &[f64], ys: &[f64]| {
        let (mut all, mut pos) = (vec![0u64; k + 1], vec![0u64; k + 1]);
        for (&pi, &yi) in ps.iter().zip(ys) {
            let b = ts.partition_point(|&t| t <= pi);
            all[b] += 1;
            pos[b] += u64::from(yi != 0.0);
        }
        (all, pos)
    };
    const CHUNK: usize = 1 << 16;
    if p.len() <= CHUNK {
        return count(p, y);
    }
    p.par_chunks(CHUNK)
        .zip(y.par_chunks(CHUNK))
        .map(|(a, b)| count(a, b))
        .reduce(
            || (vec![0u64; k + 1], vec![0u64; k + 1]),
            |(mut a1, mut p1), (a2, p2)| {
                for j in 0..=k {
                    a1[j] += a2[j];
                    p1[j] += p2[j];
                }
                (a1, p1)
            },
        )
}

/// Indices that sort `x` ascending, ties in input order: NumPy's `argsort(kind="stable")` for floats without
/// NaN (−0 and +0 tie, as they compare equal).
pub fn argsort_f64(x: &[f64]) -> Vec<u32> {
    let keys: Vec<u64> = x.iter().map(|&v| f64_key(v)).collect();
    stable_sorted(&keys).into_iter().map(|(_, i)| i).collect()
}

/// `numpy.interp(x, xp, fp)` for increasing `xp` (len ≥ 2) and the default `left` / `right`: the same search
/// and the same arithmetic (`slope · (x − xp[j]) + fp[j]`, with NumPy's NaN fallbacks), so the same bits.
pub fn interp(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let n = xp.len();
    let (left, right) = (fp[0], fp[n - 1]);
    let slopes: Vec<f64> = (0..n - 1)
        .map(|j| (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]))
        .collect();
    x.iter()
        .map(|&v| {
            if v.is_nan() {
                return v;
            }
            if v > xp[n - 1] {
                return right;
            }
            if v < xp[0] {
                return left;
            }
            if v == xp[n - 1] {
                return fp[n - 1];
            }
            // last j with xp[j] <= v (NumPy's binary search gives the same interval)
            let j = xp.partition_point(|&t| t <= v) - 1;
            if xp[j] == v {
                return fp[j];
            }
            let s = slopes[j];
            let mut r = s * (v - xp[j]) + fp[j];
            if r.is_nan() {
                r = s * (v - xp[j + 1]) + fp[j + 1];
                if r.is_nan() && fp[j] == fp[j + 1] {
                    r = fp[j];
                }
            }
            r
        })
        .collect()
}
