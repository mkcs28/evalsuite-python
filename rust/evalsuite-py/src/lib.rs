//! `evalsuite._core`: Python bindings for evalsuite-core.
//!
//! Built against the stable ABI (abi3, Python >= 3.12), so one wheel per platform serves every supported Python.
//! Arrays are read in place through `(address, length)` views of checked, C-contiguous NumPy arrays (the buffer
//! protocol joined the stable ABI only in Python 3.11); token sequences cross as lists of integer ids. The
//! Python package decides when to call these and keeps its own implementation as the reference and fallback.
//!
//! Work runs on all CPU cores (rayon; `EVALSUITE_NUM_THREADS` limits it) with the GIL released. Parallel
//! loops only compute per-example results; every sum is then taken sequentially in example order, so results
//! are bit-identical for any number of threads.

use evalsuite_core::{
    agreement, coco, curve, groups, meteor, permutation, qa, ranks, resample, surface, survival,
    ter, text,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFloat, PyInt, PyList, PyTuple};
use rayon::prelude::*;
use std::sync::{Arc, RwLock};

/// The worker pool parallel work runs on: `None` is rayon's global pool (one thread per usable CPU, which
/// already respects CPU affinity and container quotas); `set_num_threads` swaps in a pool of a chosen size at any
/// time. Results never depend on the pool size.
static POOL: RwLock<Option<Arc<rayon::ThreadPool>>> = RwLock::new(None);

/// Run `f` with the GIL released, on the configured pool.
fn detach_par<T, F>(py: Python<'_>, f: F) -> T
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    let pool = POOL.read().ok().and_then(|g| g.clone());
    py.detach(move || match pool {
        Some(p) => p.install(f),
        None => f(),
    })
}

/// Smallest number of examples per parallel task: tiny corpora run on one thread without scheduling overhead.
const MIN_PER_TASK: usize = 16;

/// A read-only view of a C-contiguous NumPy array, passed as `(data address, element count)`.
///
/// The stable ABI on Python 3.9 has no buffer protocol, so the Python side (`evalsuite._native`) passes the
/// address of an array it has checked to be C-contiguous with exactly this element type, and keeps the array
/// referenced for the duration of the call. Only reads happen here.
fn view<'a, T>(addr: usize, len: usize) -> PyResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if addr == 0 || !addr.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(PyValueError::new_err(
            "array data must be non-null and aligned",
        ));
    }
    // SAFETY: the caller guarantees `addr` points to `len` initialised, aligned, C-contiguous elements of `T`
    // that stay alive and are not written during this call (see the function comment above).
    Ok(unsafe { std::slice::from_raw_parts(addr as *const T, len) })
}

/// Booleans are read as bytes (any non-zero byte is true), never reinterpreted as Rust `bool`.
fn bools(v: (usize, usize)) -> PyResult<Vec<bool>> {
    Ok(view::<u8>(v.0, v.1)?.iter().map(|&b| b != 0).collect())
}

fn offsets(v: (usize, usize)) -> PyResult<Vec<usize>> {
    view::<i64>(v.0, v.1)?
        .iter()
        .map(|&x| {
            usize::try_from(x).map_err(|_| PyValueError::new_err("offsets must be non-negative"))
        })
        .collect()
}

fn chars(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

fn same_len(a: usize, b: usize, what: &str) -> PyResult<()> {
    if a != b {
        return Err(PyValueError::new_err(format!(
            "{what} must have the same length"
        )));
    }
    Ok(())
}

fn f64_bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_ne_bytes());
    }
    PyBytes::new(py, &out)
}

/// BLEU statistics `[hyp_len, ref_len, correct_1..N, total_1..N]` for each segment.
#[pyfunction]
fn bleu_stats(
    py: Python<'_>,
    hyps: Vec<Vec<u32>>,
    refs: Vec<Vec<Vec<u32>>>,
    order: usize,
) -> PyResult<Vec<Vec<i64>>> {
    same_len(hyps.len(), refs.len(), "hyps and refs")?;
    Ok(detach_par(py, || {
        hyps.par_iter()
            .zip(refs.par_iter())
            .with_min_len(MIN_PER_TASK)
            .map(|(h, rs)| {
                let rr: Vec<&[u32]> = rs.iter().map(|r| r.as_slice()).collect();
                text::bleu_stats(h, &rr, order)
            })
            .collect()
    }))
}

/// Self-BLEU statistics: each segment against all the others.
#[pyfunction]
fn self_bleu_stats(py: Python<'_>, toks: Vec<Vec<u32>>, order: usize) -> Vec<Vec<i64>> {
    detach_par(py, || {
        (0..toks.len())
            .into_par_iter()
            .with_min_len(MIN_PER_TASK)
            .map(|i| {
                let others: Vec<&[u32]> = toks
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, t)| t.as_slice())
                    .collect();
                text::bleu_stats(&toks[i], &others, order)
            })
            .collect()
    })
}

/// Plain Python lists or tuples of the ints 0 and 1 (not bools) -> the binary confusion counts
/// `(tp, fp, fn, tn)`, without NumPy; `None` for anything else (the caller then takes the general path).
#[pyfunction]
fn list_binary_counts(
    y_true: &Bound<'_, PyAny>,
    y_pred: &Bound<'_, PyAny>,
) -> Option<(u64, u64, u64, u64)> {
    let (a, b) = (list_bits(y_true)?, list_bits(y_pred)?);
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut c = [0u64; 4];
    for (&t, &p) in a.iter().zip(&b) {
        c[(t * 2 + p) as usize] += 1; // 0: tn, 1: fp, 2: fn, 3: tp
    }
    Some((c[3], c[1], c[2], c[0]))
}

/// The items of a plain list or tuple (not a subclass, not an array).
fn plain_items<'py>(x: &Bound<'py, PyAny>) -> Option<Vec<Bound<'py, PyAny>>> {
    if let Ok(l) = x.cast_exact::<PyList>() {
        Some(l.iter().collect())
    } else if let Ok(t) = x.cast_exact::<PyTuple>() {
        Some(t.iter().collect())
    } else {
        None
    }
}

fn list_bits(x: &Bound<'_, PyAny>) -> Option<Vec<u8>> {
    plain_items(x)?
        .iter()
        .map(|v| {
            if !v.is_exact_instance_of::<PyInt>() {
                return None;
            }
            match v.extract::<i64>().ok()? {
                0 => Some(0u8),
                1 => Some(1u8),
                _ => None,
            }
        })
        .collect()
}

/// Plain lists or tuples of finite Python floats / ints (not bools), equal length -> both as f64 vectors;
/// `None` otherwise.
fn list_floats(x: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    plain_items(x)?
        .iter()
        .map(|v| {
            if v.is_exact_instance_of::<PyFloat>() {
                v.extract::<f64>().ok().filter(|f| f.is_finite())
            } else if v.is_exact_instance_of::<PyInt>() {
                // As NumPy: ints must fit int64 (a larger one makes an object array, which is rejected).
                v.extract::<i64>().ok().map(|i| i as f64)
            } else {
                None
            }
        })
        .collect()
}

/// Regression sums of plain lists, as NumPy forms them for a single output: `(sum |e|, sum e², mean of
/// y_true, sum (y_true - mean)², n)` with `e = y_pred - y_true`; `None` when the inputs are not plain finite
/// numbers of equal, non-zero length.
#[pyfunction]
fn list_regression_sums(
    y_true: &Bound<'_, PyAny>,
    y_pred: &Bound<'_, PyAny>,
) -> Option<(f64, f64, f64, f64, usize)> {
    let (t, p) = (list_floats(y_true)?, list_floats(y_pred)?);
    if t.len() != p.len() || t.is_empty() {
        return None;
    }
    use evalsuite_core::curve::np_sum;
    let e: Vec<f64> = p.iter().zip(&t).map(|(a, b)| a - b).collect();
    let abs_e: Vec<f64> = e.iter().map(|v| v.abs()).collect();
    let sq: Vec<f64> = e.iter().map(|v| v * v).collect();
    let n = t.len();
    let mean = np_sum(&t) / n as f64;
    let dev2: Vec<f64> = t.iter().map(|v| (v - mean) * (v - mean)).collect();
    Some((np_sum(&abs_e), np_sum(&sq), mean, np_sum(&dev2), n))
}

/// Total Levenshtein distance (unit costs) and total reference length over example pairs: word or character
/// error rate numerators and denominators. Integer counts, so the result is exact whatever the thread order.
#[pyfunction]
fn levenshtein_corpus(
    py: Python<'_>,
    refs: Vec<Vec<u32>>,
    hyps: Vec<Vec<u32>>,
) -> PyResult<(u64, u64)> {
    same_len(hyps.len(), refs.len(), "references and predictions")?;
    Ok(detach_par(py, || {
        refs.par_iter()
            .zip(hyps.par_iter())
            .map(|(r, h)| (levenshtein(r, h) as u64, r.len() as u64))
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }))
}

fn levenshtein(a: &[u32], b: &[u32]) -> usize {
    // Bit-parallel (Myers 1999 / Hyyrö 2003, blocks of 64 rows): the shorter sequence is the pattern.
    let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let m = a.len();
    if m == 0 {
        return b.len();
    }
    let words = m.div_ceil(64);
    let mut symbols: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut peq: Vec<u64> = Vec::new();
    for (i, &c) in a.iter().enumerate() {
        let k = *symbols.entry(c).or_insert_with(|| {
            peq.extend(std::iter::repeat_n(0u64, words));
            peq.len() / words - 1
        });
        peq[k * words + i / 64] |= 1u64 << (i % 64);
    }
    let zeros = vec![0u64; words];
    let mut vp = vec![!0u64; words];
    let mut vn = vec![0u64; words];
    let last = 1u64 << ((m - 1) % 64);
    let mut score = m;
    for &c in b {
        let eq: &[u64] = match symbols.get(&c) {
            Some(&k) => &peq[k * words..(k + 1) * words],
            None => &zeros,
        };
        let (mut hp_carry, mut hn_carry) = (1u64, 0u64);
        for w in 0..words {
            let (pv, mv) = (vp[w], vn[w]);
            let x = eq[w] | hn_carry;
            let d0 = (((x & pv).wrapping_add(pv)) ^ pv) | x | mv;
            let mut hp = mv | !(d0 | pv);
            let mut hn = d0 & pv;
            if w == words - 1 {
                if hp & last != 0 {
                    score += 1;
                } else if hn & last != 0 {
                    score -= 1;
                }
            }
            let hpc = hp >> 63;
            hp = (hp << 1) | hp_carry;
            hp_carry = hpc;
            let hnc = hn >> 63;
            hn = (hn << 1) | hn_carry;
            hn_carry = hnc;
            vp[w] = hn | !(d0 | hp);
            vn[w] = hp & d0;
        }
    }
    score
}

#[cfg(test)]
mod levenshtein_tests {
    fn dp(a: &[u32], b: &[u32]) -> usize {
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, &x) in a.iter().enumerate() {
            let mut diag = row[0];
            row[0] = i + 1;
            for (j, &y) in b.iter().enumerate() {
                let up = row[j + 1];
                row[j + 1] = (if x == y { diag } else { diag + 1 })
                    .min(up + 1)
                    .min(row[j] + 1);
                diag = up;
            }
        }
        row[b.len()]
    }

    #[test]
    fn bit_parallel_matches_dp() {
        let mut state = 12345u64;
        let mut next = |k: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % k
        };
        for _ in 0..3000 {
            let alpha = 1 + next(6);
            let la = next(200) as usize;
            let lb = next(200) as usize;
            let a: Vec<u32> = (0..la).map(|_| next(alpha) as u32).collect();
            let b: Vec<u32> = (0..lb).map(|_| next(alpha) as u32).collect();
            assert_eq!(super::levenshtein(&a, &b), dp(&a, &b), "{a:?} {b:?}");
        }
    }
}

/// Corpus TER totals `(edits, average reference length)`, summed in example order.
#[pyfunction]
fn ter_corpus(
    py: Python<'_>,
    hyps: Vec<Vec<u32>>,
    refs: Vec<Vec<Vec<u32>>>,
) -> PyResult<(f64, f64)> {
    same_len(hyps.len(), refs.len(), "hyps and refs")?;
    Ok(detach_par(py, || {
        let per: Vec<(i64, f64)> = hyps
            .par_iter()
            .zip(refs.par_iter())
            .with_min_len(1)
            .map(|(h, rs)| {
                let best = rs.iter().map(|r| ter::ter_edits(h, r)).min().unwrap_or(0);
                let total: usize = rs.iter().map(|r| r.len()).sum();
                (best, total as f64 / rs.len().max(1) as f64)
            })
            .collect();
        let (mut edits, mut ref_len) = (0.0f64, 0.0f64);
        for (e, r) in per {
            edits += e as f64;
            ref_len += r;
        }
        (edits, ref_len)
    }))
}

/// Clipped n-gram overlaps for each (reference, prediction) pair.
#[pyfunction]
fn ngram_overlaps(
    py: Python<'_>,
    ts: Vec<Vec<u32>>,
    ps: Vec<Vec<u32>>,
    n: usize,
) -> PyResult<Vec<i64>> {
    same_len(ts.len(), ps.len(), "ts and ps")?;
    Ok(detach_par(py, || {
        ts.par_iter()
            .zip(ps.par_iter())
            .with_min_len(MIN_PER_TASK)
            .map(|(t, p)| text::ngram_overlap(t, p, n))
            .collect()
    }))
}

/// Longest-common-subsequence lengths for each (reference, prediction) pair.
#[pyfunction]
fn lcs_lengths(py: Python<'_>, ts: Vec<Vec<u32>>, ps: Vec<Vec<u32>>) -> PyResult<Vec<i64>> {
    same_len(ts.len(), ps.len(), "ts and ps")?;
    Ok(detach_par(py, || {
        ts.par_iter()
            .zip(ps.par_iter())
            .with_min_len(MIN_PER_TASK)
            .map(|(t, p)| text::lcs_length(t, p) as i64)
            .collect()
    }))
}

/// ROUGE-Lsum `(hits, reference tokens, prediction tokens)` for each (reference, prediction) pair of sentence lists.
#[pyfunction]
fn rouge_lsum_hits(
    py: Python<'_>,
    ts: Vec<Vec<Vec<u32>>>,
    ps: Vec<Vec<Vec<u32>>>,
) -> PyResult<Vec<(i64, i64, i64)>> {
    same_len(ts.len(), ps.len(), "ts and ps")?;
    Ok(detach_par(py, || {
        ts.par_iter()
            .zip(ps.par_iter())
            .with_min_len(MIN_PER_TASK)
            .map(|(t, p)| {
                let tt: Vec<&[u32]> = t.iter().map(|s| s.as_slice()).collect();
                let pp: Vec<&[u32]> = p.iter().map(|s| s.as_slice()).collect();
                text::rouge_lsum_hits(&tt, &pp)
            })
            .collect()
    }))
}

/// Corpus chrF statistics (summed best-reference statistics of every example, in example order).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn chrf_corpus(
    py: Python<'_>,
    hyp_lines: Vec<String>,
    hyp_words: Vec<Vec<u32>>,
    ref_lines: Vec<Vec<String>>,
    ref_words: Vec<Vec<Vec<u32>>>,
    char_order: usize,
    word_order: usize,
    beta: f64,
    eps_smoothing: bool,
) -> PyResult<Vec<f64>> {
    let n = hyp_lines.len();
    if hyp_words.len() != n || ref_lines.len() != n || ref_words.len() != n {
        return Err(PyValueError::new_err(
            "all inputs must describe the same examples",
        ));
    }
    Ok(detach_par(py, || {
        let per: Vec<Option<Vec<f64>>> = (0..n)
            .into_par_iter()
            .with_min_len(MIN_PER_TASK)
            .map(|i| {
                let hc = chars(&hyp_lines[i]);
                let h = text::ChrfText {
                    chars: &hc,
                    words: &hyp_words[i],
                };
                let rcs: Vec<Vec<u32>> = ref_lines[i].iter().map(|s| chars(s)).collect();
                let rs: Vec<text::ChrfText<'_>> = rcs
                    .iter()
                    .zip(ref_words[i].iter())
                    .map(|(c, w)| text::ChrfText { chars: c, words: w })
                    .collect();
                text::chrf_segment(&h, &rs, char_order, word_order, beta, eps_smoothing)
            })
            .collect();
        let mut total = vec![0.0f64; 3 * (char_order + word_order)];
        for best in per.into_iter().flatten() {
            for (t, v) in total.iter_mut().zip(best) {
                *t += v;
            }
        }
        total
    }))
}

/// chrF F-score from statistics (exposed for parity tests).
#[pyfunction]
fn chrf_f(stats: Vec<f64>, order: usize, beta: f64, eps_smoothing: bool) -> f64 {
    text::chrf_f(&stats, order, beta, eps_smoothing)
}

/// METEOR per example: the best score over its references. `stem_of[w]` is the stem id of word id `w`
/// (omit it to skip the stem stage).
#[pyfunction]
#[pyo3(signature = (hyps, refs, stem_of, alpha, beta, gamma))]
fn meteor_scores(
    py: Python<'_>,
    hyps: Vec<Vec<u32>>,
    refs: Vec<Vec<Vec<u32>>>,
    stem_of: Option<Vec<u32>>,
    alpha: f64,
    beta: f64,
    gamma: f64,
) -> PyResult<Vec<f64>> {
    same_len(hyps.len(), refs.len(), "hyps and refs")?;
    if let Some(st) = &stem_of {
        let max_id = hyps
            .iter()
            .flatten()
            .chain(refs.iter().flatten().flatten())
            .copied()
            .max();
        if max_id.is_some_and(|m| m as usize >= st.len()) {
            return Err(PyValueError::new_err("stem_of must cover every word id"));
        }
    }
    Ok(detach_par(py, || {
        let stem = |ws: &[u32]| -> Vec<u32> {
            stem_of
                .as_ref()
                .map(|st| ws.iter().map(|&w| st[w as usize]).collect())
                .unwrap_or_default()
        };
        hyps.par_iter()
            .zip(refs.par_iter())
            .with_min_len(MIN_PER_TASK)
            .map(|(h, rs)| {
                let hs = stem(h);
                let mut best = f64::NEG_INFINITY;
                for r in rs {
                    let rst = stem(r);
                    let st = stem_of.as_ref().map(|_| (hs.as_slice(), rst.as_slice()));
                    let v = meteor::meteor_single(h, r, st, alpha, beta, gamma);
                    if v > best {
                        best = v;
                    }
                }
                best
            })
            .collect()
    }))
}

/// COCOeval greedy matching for padded images; returns `(dt_matched, dt_ignore)` as bytes of bools `[p][t][d]`.
/// Arrays are passed as `(address, length)` views: `ious` float64 `[p][d][g]`, `gign`/`crowd` bool `[p][g]`,
/// `dt_out` bool `[p][d]`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn coco_match<'py>(
    py: Python<'py>,
    ious: (usize, usize),
    gign: (usize, usize),
    crowd: (usize, usize),
    dt_out: (usize, usize),
    n_images: usize,
    d_max: usize,
    g_max: usize,
    thresholds: Vec<f64>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if ious.1 != n_images * d_max * g_max
        || gign.1 != n_images * g_max
        || crowd.1 != n_images * g_max
        || dt_out.1 != n_images * d_max
    {
        return Err(PyValueError::new_err(
            "array sizes do not match n_images, d_max and g_max",
        ));
    }
    let ious: &[f64] = view(ious.0, ious.1)?;
    let (gi, cr, out) = (bools(gign)?, bools(crowd)?, bools(dt_out)?);
    let (dtm, dt_ig) = detach_par(py, || {
        coco::match_images(ious, &gi, &cr, &out, n_images, d_max, g_max, &thresholds)
    });
    let to_bytes = |v: Vec<bool>| -> Vec<u8> { v.into_iter().map(u8::from).collect() };
    Ok((
        PyBytes::new(py, &to_bytes(dtm)),
        PyBytes::new(py, &to_bytes(dt_ig)),
    ))
}

/// Full COCO bbox evaluation. Views: `gt_boxes`/`dt_boxes` float64 `[n][4]`, `gt_labels`/`dt_labels` int64,
/// `gt_crowd` bool, `gt_area`/`dt_scores` float64, `gt_off`/`dt_off` int64 image offsets (`n_images + 1`).
/// Returns `(classes, precision bytes [t][r][k][a][m], recall bytes [t][k][a][m])`.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn coco_evaluate<'py>(
    py: Python<'py>,
    gt_boxes: (usize, usize),
    gt_labels: (usize, usize),
    gt_crowd: (usize, usize),
    gt_area: (usize, usize),
    gt_off: (usize, usize),
    dt_boxes: (usize, usize),
    dt_labels: (usize, usize),
    dt_scores: (usize, usize),
    dt_off: (usize, usize),
    iou_thrs: Vec<f64>,
    max_dets: Vec<usize>,
    areas: Vec<(f64, f64)>,
    rec_thrs: Vec<f64>,
) -> PyResult<(Vec<i64>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (go, doff) = (offsets(gt_off)?, offsets(dt_off)?);
    let (n_gt, n_dt) = (gt_labels.1, dt_labels.1);
    let monotone = |o: &[usize], n: usize| {
        !o.is_empty() && o[0] == 0 && *o.last().unwrap() == n && o.windows(2).all(|w| w[0] <= w[1])
    };
    if go.len() != doff.len()
        || !monotone(&go, n_gt)
        || !monotone(&doff, n_dt)
        || gt_boxes.1 != 4 * n_gt
        || gt_crowd.1 != n_gt
        || gt_area.1 != n_gt
        || dt_boxes.1 != 4 * n_dt
        || dt_scores.1 != n_dt
    {
        return Err(PyValueError::new_err("inconsistent detection arrays"));
    }
    let crowd = bools(gt_crowd)?;
    let img = coco::Images {
        gt_boxes: view(gt_boxes.0, gt_boxes.1)?,
        gt_labels: view(gt_labels.0, gt_labels.1)?,
        gt_crowd: &crowd,
        gt_area: view(gt_area.0, gt_area.1)?,
        gt_off: &go,
        dt_boxes: view(dt_boxes.0, dt_boxes.1)?,
        dt_labels: view(dt_labels.0, dt_labels.1)?,
        dt_scores: view(dt_scores.0, dt_scores.1)?,
        dt_off: &doff,
    };
    let ev = detach_par(py, || {
        coco::evaluate(&img, &iou_thrs, &max_dets, &areas, &rec_thrs)
    });
    Ok((
        ev.cats,
        f64_bytes(py, &ev.precision),
        f64_bytes(py, &ev.recall),
    ))
}

/// MinHash signatures: for each set (shingle hashes `h[off[i]..off[i+1]]`) and permutation j, the minimum of
/// (a[j]·h + b[j]) mod (2^61 − 1) with exact 128-bit arithmetic (as Python's integers), or u64::MAX for an
/// empty set. Returns n × n_perm values, row-major.
#[pyfunction]
fn minhash(
    py: Python<'_>,
    hashes: (usize, usize),
    offsets: Vec<u64>,
    a: Vec<u64>,
    b: Vec<u64>,
) -> PyResult<Vec<u64>> {
    let hs: &[u64] = view(hashes.0, hashes.1)?;
    if a.len() != b.len() || offsets.is_empty() {
        return Err(PyValueError::new_err(
            "a and b must match and offsets must not be empty",
        ));
    }
    if *offsets.last().unwrap() as usize != hs.len() || offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err(PyValueError::new_err(
            "offsets must be non-decreasing and end at the number of hashes",
        ));
    }
    const P: u128 = (1u128 << 61) - 1;
    let n = offsets.len() - 1;
    let k = a.len();
    Ok(detach_par(py, || {
        let mut out = vec![u64::MAX; n * k];
        out.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
            let set = &hs[offsets[i] as usize..offsets[i + 1] as usize];
            if set.is_empty() {
                return;
            }
            for j in 0..k {
                let (aj, bj) = (a[j] as u128, b[j] as u128);
                let mut best = u128::MAX;
                for &h in set {
                    let v = (aj * h as u128 + bj) % P;
                    if v < best {
                        best = v;
                    }
                }
                row[j] = best as u64;
            }
        });
        out
    }))
}

/// Pool-adjacent-violators on per-x means `y` with weights `w` (float64 views of `n` elements): the pooled block
/// values and block lengths. The same operations in the same order as `evalsuite.recalibration._pava`, so results
/// are identical bit for bit.
#[pyfunction]
fn pava(py: Python<'_>, y: (usize, usize), w: (usize, usize)) -> PyResult<(Vec<f64>, Vec<u64>)> {
    let ys: &[f64] = view(y.0, y.1)?;
    let ws: &[f64] = view(w.0, w.1)?;
    if ys.len() != ws.len() {
        return Err(PyValueError::new_err("y and w must have the same length"));
    }
    Ok(detach_par(py, || {
        let mut vals: Vec<f64> = Vec::with_capacity(ys.len());
        let mut wts: Vec<f64> = Vec::with_capacity(ys.len());
        let mut lens: Vec<u64> = Vec::with_capacity(ys.len());
        for (&v, &wt) in ys.iter().zip(ws) {
            vals.push(v);
            wts.push(wt);
            lens.push(1);
            while vals.len() > 1 && vals[vals.len() - 2] > vals[vals.len() - 1] {
                let v2 = vals.pop().unwrap();
                let w2 = wts.pop().unwrap();
                let l2 = lens.pop().unwrap();
                let last = vals.len() - 1;
                let tot = wts[last] + w2;
                vals[last] = (vals[last] * wts[last] + v2 * w2) / tot;
                wts[last] = tot;
                lens[last] += l2;
            }
        }
        (vals, lens)
    }))
}

/// Harrell's concordance sums `(numerator, denominator, comparable pairs)`. `time`, `risk` and `weight` are float64
/// views and `event` a uint8 view, all of `n` elements, kept alive and unchanged by the caller during the call.
#[pyfunction]
fn concordance(
    py: Python<'_>,
    time: (usize, usize),
    event: (usize, usize),
    risk: (usize, usize),
    weight: (usize, usize),
    tol: f64,
) -> PyResult<(f64, f64, u64)> {
    let t: &[f64] = view(time.0, time.1)?;
    let e: &[u8] = view(event.0, event.1)?;
    let r: &[f64] = view(risk.0, risk.1)?;
    let w: &[f64] = view(weight.0, weight.1)?;
    if e.len() != t.len() || r.len() != t.len() || w.len() != t.len() {
        return Err(PyValueError::new_err(
            "time, event, risk and weight must have the same length",
        ));
    }
    Ok(detach_par(py, || survival::concordance(t, e, r, w, tol)))
}

#[allow(clippy::too_many_arguments)]
/// [`concordance`] on every row of `indices` (an int64 view of `rows × n` subject indices), resamples in
/// parallel. Each row gathers time, event, risk and weight at its indices, exactly as NumPy fancy indexing.
#[pyfunction]
fn concordance_resamples(
    py: Python<'_>,
    time: (usize, usize),
    event: (usize, usize),
    risk: (usize, usize),
    weight: (usize, usize),
    tol: f64,
    indices: (usize, usize),
    rows: usize,
) -> PyResult<Vec<(f64, f64, u64)>> {
    let t: &[f64] = view(time.0, time.1)?;
    let e: &[u8] = view(event.0, event.1)?;
    let r: &[f64] = view(risk.0, risk.1)?;
    let w: &[f64] = view(weight.0, weight.1)?;
    let idx: &[i64] = view(indices.0, indices.1)?;
    let n = t.len();
    if e.len() != n || r.len() != n || w.len() != n || rows == 0 || !idx.len().is_multiple_of(rows)
    {
        return Err(PyValueError::new_err("inconsistent lengths"));
    }
    if idx.iter().any(|&i| i < 0 || i as usize >= n) {
        return Err(PyValueError::new_err("index out of range"));
    }
    let m = idx.len() / rows;
    Ok(detach_par(py, || {
        idx.par_chunks(m)
            .map(|row| {
                let tt: Vec<f64> = row.iter().map(|&i| t[i as usize]).collect();
                let ee: Vec<u8> = row.iter().map(|&i| e[i as usize]).collect();
                let rr: Vec<f64> = row.iter().map(|&i| r[i as usize]).collect();
                let ww: Vec<f64> = row.iter().map(|&i| w[i as usize]).collect();
                survival::concordance(&tt, &ee, &rr, &ww, tol)
            })
            .collect()
    }))
}

/// Counts of each code `0..k` in every resample. `codes` is a uint32 view, `indices` an int64 view of
/// `rows × n` indices. Returns uint64 bytes (`rows × k`).
#[pyfunction]
fn code_counts<'py>(
    py: Python<'py>,
    codes: (usize, usize),
    k: usize,
    indices: (usize, usize),
    rows: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let codes: &[u32] = view(codes.0, codes.1)?;
    let idx: &[i64] = view(indices.0, indices.1)?;
    let out = py
        .detach(|| resample::code_counts(codes, k, idx, rows))
        .ok_or_else(|| PyValueError::new_err("index or code out of range"))?;
    let mut bytes = Vec::with_capacity(out.len() * 8);
    for v in out {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    Ok(PyBytes::new(py, &bytes))
}

/// Fill `out` (a writable, C-contiguous int64 NumPy array of `rows × n` elements, given as an `(address, length)`
/// view that the caller keeps alive and does not touch during the call) with bootstrap indices from the core's
/// seeded generator. `strata` is `(members, offsets)`: an int64 view of each stratum's members, concatenated, and
/// the stratum boundaries.
#[pyfunction]
#[pyo3(signature = (out, n, seed, strata=None))]
fn bootstrap_indices(
    py: Python<'_>,
    out: (usize, usize),
    n: usize,
    seed: u64,
    strata: Option<((usize, usize), Vec<usize>)>,
) -> PyResult<()> {
    let groups = match &strata {
        None => None,
        Some((members, offsets)) => {
            let m: &[i64] = view(members.0, members.1)?;
            let ok = offsets.first() == Some(&0)
                && offsets.last() == Some(&n)
                && offsets.windows(2).all(|w| w[0] < w[1])
                && m.len() == n
                && m.iter().all(|&i| i >= 0 && (i as usize) < n);
            if !ok {
                return Err(PyValueError::new_err("invalid strata"));
            }
            Some((m, offsets.as_slice()))
        }
    };
    if n == 0 || !out.1.is_multiple_of(n) {
        return Err(PyValueError::new_err("output size must be a multiple of n"));
    }
    if out.1 > 0 && (out.0 == 0 || !out.0.is_multiple_of(std::mem::align_of::<i64>())) {
        return Err(PyValueError::new_err("invalid output buffer"));
    }
    let dst: &mut [i64] = if out.1 == 0 {
        &mut []
    } else {
        // SAFETY: the caller passes a live, aligned, writable int64 buffer of exactly `out.1` elements that
        // nothing else reads or writes until this call returns (see `_native.array_view` and `resample_indices`).
        unsafe { std::slice::from_raw_parts_mut(out.0 as *mut i64, out.1) }
    };
    detach_par(py, || {
        resample::fill_bootstrap_indices(dst, n, seed, groups)
    });
    Ok(())
}

/// An `(address, element count)` array view.
type View = (usize, usize);

/// ROC AUC and average precision of binary curves, one per column, in parallel. Each column is
/// `(y, score, weight)` float64 views of equal length. Returns `(auc, ap, positive weight, negative weight)` per
/// column; AUC/AP are NaN where undefined (the caller raises).
#[pyfunction]
fn curve_scores(
    py: Python<'_>,
    columns: Vec<(View, View, View)>,
) -> PyResult<Vec<(f64, f64, f64, f64)>> {
    let mut cols: Vec<(&[f64], &[f64], &[f64])> = Vec::with_capacity(columns.len());
    for (y, s, w) in &columns {
        let (y, s, w): (&[f64], &[f64], &[f64]) =
            (view(y.0, y.1)?, view(s.0, s.1)?, view(w.0, w.1)?);
        same_len(y.len(), s.len(), "y and score")?;
        same_len(w.len(), s.len(), "weights and score")?;
        cols.push((y, s, w));
    }
    Ok(detach_par(py, || {
        cols.par_iter()
            .map(|&(y, s, w)| curve::curve_scores(y, s, w))
            .collect()
    }))
}

/// Binary-curve scores `(auc, ap, positive weight, negative weight)` of every bootstrap resample: `y`, `score`
/// and optional `w` are float64 views of the full data, `indices` an int64 view of `rows × n` resample indices.
#[pyfunction]
#[pyo3(signature = (y, score, w, indices, rows))]
fn bootstrap_curves(
    py: Python<'_>,
    y: View,
    score: View,
    w: Option<View>,
    indices: View,
    rows: usize,
) -> PyResult<Vec<(f64, f64, f64, f64)>> {
    let (y, s): (&[f64], &[f64]) = (view(y.0, y.1)?, view(score.0, score.1)?);
    same_len(y.len(), s.len(), "y and score")?;
    let w: Option<&[f64]> = match w {
        Some(v) => {
            let w: &[f64] = view(v.0, v.1)?;
            same_len(w.len(), s.len(), "weights and score")?;
            Some(w)
        }
        None => None,
    };
    let idx: &[i64] = view(indices.0, indices.1)?;
    if rows == 0 || !idx.len().is_multiple_of(rows) {
        return Err(PyValueError::new_err("indices must hold rows × n entries"));
    }
    let len = s.len() as i64;
    if idx.iter().any(|&i| i < 0 || i >= len) {
        return Err(PyValueError::new_err("resample index out of range"));
    }
    Ok(detach_par(py, || {
        curve::bootstrap_curves(y, s, w, idx, rows)
    }))
}

/// Regression metric of every bootstrap resample, as the NumPy batch in `stats._resolve._batch_regression`
/// computes it (row means and sums are NumPy's pairwise sums), one resample per task in parallel. `kind`: 0 MAE,
/// 1 mean bias, 2 max error, 3 MSE, 4 RMSE, 5 R². `err` is `y_pred - y_true`; `yt` is `y_true` (used by R²).
#[pyfunction]
fn bootstrap_regression(
    py: Python<'_>,
    err: View,
    yt: View,
    indices: View,
    rows: usize,
    kind: u8,
) -> PyResult<Vec<f64>> {
    let (e, t): (&[f64], &[f64]) = (view(err.0, err.1)?, view(yt.0, yt.1)?);
    same_len(e.len(), t.len(), "err and y_true")?;
    let idx: &[i64] = view(indices.0, indices.1)?;
    if rows == 0 || !idx.len().is_multiple_of(rows) || idx.is_empty() || kind > 5 {
        return Err(PyValueError::new_err("indices must hold rows × n entries"));
    }
    let len = e.len() as i64;
    if idx.iter().any(|&i| i < 0 || i >= len) {
        return Err(PyValueError::new_err("resample index out of range"));
    }
    let m = idx.len() / rows;
    use evalsuite_core::curve::np_sum;
    Ok(detach_par(py, || {
        idx.par_chunks(m)
            .map(|row| {
                let er: Vec<f64> = row.iter().map(|&i| e[i as usize]).collect();
                let mf = m as f64;
                match kind {
                    0 => np_sum(&er.iter().map(|x| x.abs()).collect::<Vec<_>>()) / mf,
                    1 => np_sum(&er) / mf,
                    2 => er.iter().map(|x| x.abs()).fold(f64::NEG_INFINITY, f64::max),
                    3 | 4 => {
                        let v = np_sum(&er.iter().map(|x| x * x).collect::<Vec<_>>()) / mf;
                        if kind == 4 { v.sqrt() } else { v }
                    }
                    _ => {
                        let tr: Vec<f64> = row.iter().map(|&i| t[i as usize]).collect();
                        let mean = np_sum(&tr) / mf;
                        let ss_res = np_sum(&er.iter().map(|x| x * x).collect::<Vec<_>>());
                        let ss_tot = np_sum(
                            &tr.iter()
                                .map(|x| (x - mean) * (x - mean))
                                .collect::<Vec<_>>(),
                        );
                        if ss_tot == 0.0 {
                            if ss_res == 0.0 { 1.0 } else { 0.0 }
                        } else {
                            1.0 - ss_res / ss_tot
                        }
                    }
                }
            })
            .collect()
    }))
}

/// Leave-one-block-out binary-curve scores (jackknife): `group_of` is a uint32 view giving each observation's
/// block in `0..groups`.
#[pyfunction]
#[pyo3(signature = (y, score, w, group_of, groups))]
fn leave_group_out_curves(
    py: Python<'_>,
    y: View,
    score: View,
    w: Option<View>,
    group_of: View,
    groups: usize,
) -> PyResult<Vec<(f64, f64, f64, f64)>> {
    let (y, s): (&[f64], &[f64]) = (view(y.0, y.1)?, view(score.0, score.1)?);
    same_len(y.len(), s.len(), "y and score")?;
    let w: Option<&[f64]> = match w {
        Some(v) => {
            let w: &[f64] = view(v.0, v.1)?;
            same_len(w.len(), s.len(), "weights and score")?;
            Some(w)
        }
        None => None,
    };
    let g: &[u32] = view(group_of.0, group_of.1)?;
    same_len(g.len(), s.len(), "group_of and score")?;
    if g.iter().any(|&x| x as usize >= groups) {
        return Err(PyValueError::new_err("group index out of range"));
    }
    Ok(detach_par(py, || {
        curve::leave_group_out_curves(y, s, w, g, groups)
    }))
}

/// Four float64 byte buffers: tz of positives, tz of negatives, tx, ty.
type RankBytes<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
);

/// DeLong rankings of each score column (float64 views) against binary labels (a bool view): per column
/// `(tz positives, tz negatives, tx, ty)` as float64 bytes, columns in parallel.
#[pyfunction]
fn delong_ranks<'py>(
    py: Python<'py>,
    positive: View,
    columns: Vec<View>,
) -> PyResult<Vec<RankBytes<'py>>> {
    let p: Vec<bool> = bools(positive)?;
    let mut cols: Vec<&[f64]> = Vec::with_capacity(columns.len());
    for c in &columns {
        let s: &[f64] = view(c.0, c.1)?;
        same_len(s.len(), p.len(), "scores and labels")?;
        cols.push(s);
    }
    let out: Vec<_> = detach_par(py, || {
        cols.par_iter()
            .map(|s| ranks::delong_ranks(&p, s))
            .collect()
    });
    Ok(out
        .into_iter()
        .map(|(a, b, c, d)| {
            (
                f64_bytes(py, &a),
                f64_bytes(py, &b),
                f64_bytes(py, &c),
                f64_bytes(py, &d),
            )
        })
        .collect())
}

/// Exact-match (`f1 = false`) or token-F1 score per prediction against its references (best reference),
/// with SQuAD normalisation when `normalize`. `None` when any text is non-ASCII (the caller uses Python).
#[pyfunction]
fn qa_scores(
    py: Python<'_>,
    preds: Vec<String>,
    refs: Vec<Vec<String>>,
    normalize: bool,
    f1: bool,
) -> PyResult<Option<Vec<f64>>> {
    same_len(preds.len(), refs.len(), "predictions and references")?;
    Ok(detach_par(py, || {
        let prep = |t: &str| -> Option<String> {
            if normalize {
                qa::normalize(t)
            } else if t.is_ascii() {
                Some(t.to_owned())
            } else {
                None
            }
        };
        let p: Option<Vec<String>> = preds.iter().map(|t| prep(t)).collect();
        let r: Option<Vec<Vec<String>>> = refs
            .iter()
            .map(|rs| rs.iter().map(|t| prep(t)).collect())
            .collect();
        let (p, r) = (p?, r?);
        Some(
            p.par_iter()
                .zip(r.par_iter())
                .with_min_len(256)
                .map(|(h, rs)| {
                    if f1 {
                        rs.iter()
                            .map(|x| qa::f1(h, x))
                            .fold(f64::NEG_INFINITY, f64::max)
                    } else {
                        f64::from(u8::from(rs.iter().any(|x| x == h)))
                    }
                })
                .collect(),
        )
    }))
}

/// SQuAD normalisation of each text; `None` for non-ASCII texts (normalise those in Python).
#[pyfunction]
fn squad_normalize(py: Python<'_>, texts: Vec<String>) -> Vec<Option<String>> {
    detach_par(py, || texts.iter().map(|t| qa::normalize(t)).collect())
}

/// Nearest-surface distances both ways (A→B, B→A, float64 bytes, in `np.argwhere` order of each surface)
/// between two non-empty binary masks (bool views) of shape `dims` (2 or 3 axes), with `spacing` per axis.
#[pyfunction]
fn surface_distances<'py>(
    py: Python<'py>,
    a: View,
    b: View,
    dims: Vec<usize>,
    spacing: Vec<f64>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if !(2..=3).contains(&dims.len()) || spacing.len() != dims.len() {
        return Err(PyValueError::new_err(
            "masks must have 2 or 3 axes, with one spacing per axis",
        ));
    }
    if spacing.iter().any(|&s| !(s > 0.0 && s.is_finite())) {
        return Err(PyValueError::new_err("spacing must be positive and finite"));
    }
    let size = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
    let (ma, mb) = (bools(a)?, bools(b)?);
    if size != Some(ma.len()) || ma.len() != mb.len() {
        return Err(PyValueError::new_err("mask size does not match dims"));
    }
    let (da, db) = detach_par(py, || {
        let sa = surface::surface_points(&ma, &dims);
        let sb = surface::surface_points(&mb, &dims);
        if sa.is_empty() || sb.is_empty() {
            return (Vec::new(), Vec::new());
        }
        (
            surface::nearest(&sa, &sb, &dims, &spacing),
            surface::nearest(&sb, &sa, &dims, &spacing),
        )
    });
    Ok((f64_bytes(py, &da), f64_bytes(py, &db)))
}

/// Nearest data row (Euclidean) of every query row: distances (float64 bytes) and indices (smallest index among
/// ties). `data` and `queries` are float64 views of row-major `n × dim` and `m × dim` arrays.
#[pyfunction]
fn kd_nearest<'py>(
    py: Python<'py>,
    data: View,
    queries: View,
    dim: usize,
) -> PyResult<(Bound<'py, PyBytes>, Vec<u64>)> {
    let (x, q) = (
        view::<f64>(data.0, data.1)?,
        view::<f64>(queries.0, queries.1)?,
    );
    if dim == 0 || x.len() % dim != 0 || q.len() % dim != 0 || x.is_empty() {
        return Err(PyValueError::new_err(
            "data and queries must be non-empty n × dim arrays",
        ));
    }
    let (d, i) = detach_par(py, || evalsuite_core::kdtree::nearest(x, q, dim));
    Ok((f64_bytes(py, &d), i))
}

/// Every pair `i < j` of rows of a row-major `n × dim` float64 view within Euclidean distance `r`, sorted.
#[pyfunction]
fn kd_pairs(py: Python<'_>, data: View, dim: usize, r: f64) -> PyResult<Vec<(u64, u64)>> {
    let x = view::<f64>(data.0, data.1)?;
    if dim == 0 || x.len() % dim != 0 {
        return Err(PyValueError::new_err("data must be an n × dim array"));
    }
    Ok(detach_par(py, || {
        evalsuite_core::kdtree::pairs_within(x, dim, r)
    }))
}

/// Exact optimal transport cost (earth mover's distance): float64 views of the supplies `a` (n), demands `b` (m)
/// and the row-major n × m costs.
#[pyfunction]
fn transport_cost(py: Python<'_>, a: View, b: View, cost: View) -> PyResult<f64> {
    let (a, b, c) = (
        view::<f64>(a.0, a.1)?,
        view::<f64>(b.0, b.1)?,
        view::<f64>(cost.0, cost.1)?,
    );
    if a.is_empty() || b.is_empty() || c.len() != a.len() * b.len() {
        return Err(PyValueError::new_err(
            "cost must be len(a) × len(b) and both non-empty",
        ));
    }
    Ok(detach_par(py, || {
        evalsuite_core::transport::transport_cost(a, b, c)
    }))
}

/// Ranks (float64 bytes) of a float64 (`kind` "f", no NaN) or int64 (`kind` "i") array, ties by `method`
/// ("average", "min", "max", "dense", "ordinal"): the values of `_stats._rank1`, by a stable radix sort.
#[pyfunction]
fn rankdata<'py>(
    py: Python<'py>,
    x: View,
    kind: &str,
    method: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    use evalsuite_core::rank::{self, Method};
    let m = match method {
        "average" => Method::Average,
        "min" => Method::Min,
        "max" => Method::Max,
        "dense" => Method::Dense,
        "ordinal" => Method::Ordinal,
        _ => return Err(PyValueError::new_err("unknown rank method")),
    };
    let v = match kind {
        "f" => {
            let xs = view::<f64>(x.0, x.1)?;
            detach_par(py, || rank::rank_f64(xs, m))
        }
        "i" => {
            let xs = view::<i64>(x.0, x.1)?;
            detach_par(py, || rank::rank_i64(xs, m))
        }
        _ => return Err(PyValueError::new_err("kind must be 'f' or 'i'")),
    };
    Ok(f64_bytes(py, &v))
}

/// Bucket counts for a decision curve: (all, positives) per "j sorted thresholds ≤ risk", j = 0..=k.
#[pyfunction]
fn threshold_buckets(py: Python<'_>, p: View, y: View, ts: View) -> PyResult<(Vec<u64>, Vec<u64>)> {
    let (p, y, ts) = (
        view::<f64>(p.0, p.1)?,
        view::<f64>(y.0, y.1)?,
        view::<f64>(ts.0, ts.1)?,
    );
    if p.len() != y.len() {
        return Err(PyValueError::new_err("p and y must have the same length"));
    }
    Ok(detach_par(py, || {
        evalsuite_core::rank::threshold_buckets(p, y, ts)
    }))
}

/// Multiple-testing step: the running maximum (`step_up = false`, Holm) or the running minimum from the end
/// (`step_up = true`, Hochberg / BH / BY) of `scaled` (p-values in ascending order, already scaled), capped at
/// 1 and written back to each p-value's original position `order[i]` (float64 bytes). Max, min and the cap are
/// exact, so this equals NumPy's `maximum.accumulate` / `minimum.accumulate`, `minimum(..., 1)` and the scatter.
#[pyfunction]
fn step_adjust<'py>(
    py: Python<'py>,
    scaled: View,
    order: View,
    step_up: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let (s, o) = (
        view::<f64>(scaled.0, scaled.1)?,
        view::<i64>(order.0, order.1)?,
    );
    let m = s.len();
    if o.len() != m || o.iter().any(|&i| i < 0 || i as usize >= m) {
        return Err(PyValueError::new_err(
            "order must be a permutation of the p-values' positions",
        ));
    }
    let out = detach_par(py, || {
        let mut out = vec![0.0f64; m];
        if step_up {
            let mut run = f64::INFINITY;
            for i in (0..m).rev() {
                if s[i] < run || i == m - 1 {
                    run = s[i];
                }
                out[o[i] as usize] = if run < 1.0 { run } else { 1.0 };
            }
        } else {
            let mut run = f64::NEG_INFINITY;
            for i in 0..m {
                if s[i] > run || i == 0 {
                    run = s[i];
                }
                out[o[i] as usize] = if run < 1.0 { run } else { 1.0 };
            }
        }
        out
    });
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_ne_bytes()).collect();
    Ok(PyBytes::new(py, &bytes))
}

/// Stable ascending order (int64 bytes) of a float64 array without NaN.
#[pyfunction]
fn argsort_f64<'py>(py: Python<'py>, x: View) -> PyResult<Bound<'py, PyBytes>> {
    let xs = view::<f64>(x.0, x.1)?;
    let idx: Vec<i64> = detach_par(py, || {
        evalsuite_core::rank::argsort_f64(xs)
            .into_iter()
            .map(i64::from)
            .collect()
    });
    let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_ne_bytes()).collect();
    Ok(PyBytes::new(py, &bytes))
}

/// `numpy.interp` (float64 bytes) for increasing `xp` with at least two points.
#[pyfunction]
fn interp<'py>(py: Python<'py>, x: View, xp: View, fp: View) -> PyResult<Bound<'py, PyBytes>> {
    let (x, xp, fp) = (
        view::<f64>(x.0, x.1)?,
        view::<f64>(xp.0, xp.1)?,
        view::<f64>(fp.0, fp.1)?,
    );
    if xp.len() < 2 || xp.len() != fp.len() {
        return Err(PyValueError::new_err(
            "xp and fp need the same length, at least 2",
        ));
    }
    let v = detach_par(py, || evalsuite_core::rank::interp(x, xp, fp));
    Ok(f64_bytes(py, &v))
}

/// Clopper–Pearson bounds `(low, high)` for `k` successes of `n` at error rate `alpha` (bit for bit as the
/// Python reference in `_special.py`).
#[pyfunction]
fn clopper_pearson(k: u64, n: u64, alpha: f64) -> PyResult<(f64, f64)> {
    if n == 0 || k > n {
        return Err(PyValueError::new_err("need 0 <= k <= n and n > 0"));
    }
    Ok(evalsuite_core::special::clopper_pearson(k, n, alpha))
}

/// (I_x(a, b), 1 − I_x(a, b)) for 0 < x < 1 with y = 1 − x, as `_special._ibeta_parts` (identical bits).
#[pyfunction]
fn ibeta_parts(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    evalsuite_core::special::ibeta_parts(a, b, x, y)
}

/// x with I_x(a, b) = p (the inverse regularized incomplete beta function).
#[pyfunction]
fn betaincinv(a: f64, b: f64, p: f64) -> f64 {
    evalsuite_core::special::betaincinv(a, b, p)
}

/// Mean empirical CRPS of a row-major `len(y) × m` ensemble with at most 64 members, in one call: `(0, mean)`,
/// or `(1, nan)` when `y` is not finite, `(2, nan)` when a member is not finite. The mean is NumPy's
/// (pairwise sum / n), so this equals `crps_ensemble(...)` followed by `numpy.mean`, bit for bit.
#[pyfunction]
fn crps_ensemble_mean(py: Python<'_>, y: View, ensemble: View, m: usize) -> PyResult<(u8, f64)> {
    let (y, e) = (view::<f64>(y.0, y.1)?, view::<f64>(ensemble.0, ensemble.1)?);
    if m == 0 || m > evalsuite_core::special::NET_MAX || y.is_empty() || e.len() != y.len() * m {
        return Err(PyValueError::new_err(
            "ensemble must be len(y) × m with 0 < m <= 64",
        ));
    }
    Ok(detach_par(py, || {
        if !y.iter().all(|v| v.is_finite()) {
            return (1, f64::NAN);
        }
        if !e.iter().all(|v| v.is_finite()) {
            return (2, f64::NAN);
        }
        let per = evalsuite_core::special::crps_ensemble(y, e, &[], m);
        (0, evalsuite_core::curve::np_sum(&per) / per.len() as f64)
    }))
}

/// Per-row empirical CRPS (float64 bytes) of the row-major `len(y) × m` finite ensemble; `sorted` is the same
/// ensemble sorted along rows, or empty to sort it here. `None` when a member is not finite.
#[pyfunction]
fn crps_ensemble<'py>(
    py: Python<'py>,
    y: View,
    ensemble: View,
    sorted: View,
    m: usize,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let (y, e, s) = (
        view::<f64>(y.0, y.1)?,
        view::<f64>(ensemble.0, ensemble.1)?,
        view::<f64>(sorted.0, sorted.1)?,
    );
    if m == 0 || e.len() != y.len() * m || !(s.is_empty() || s.len() == e.len()) {
        return Err(PyValueError::new_err(
            "ensemble must be len(y) × m with m > 0",
        ));
    }
    let v = detach_par(py, || {
        if e.iter().all(|x| x.is_finite()) {
            Some(evalsuite_core::special::crps_ensemble(y, e, s, m))
        } else {
            None
        }
    });
    Ok(v.map(|v| f64_bytes(py, &v)))
}

/// Calibration bin sums `(Σw, Σw·y, Σw·p)` per bin (`len(inner_edges) + 2` bins, as `np.bincount` with
/// `minlength = len(edges)`), from float64 views of `y`, `p` and `w` and the inner bin edges.
#[pyfunction]
fn calibration_bins(
    py: Python<'_>,
    y: View,
    p: View,
    w: View,
    inner_edges: Vec<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (y, p, w): (&[f64], &[f64], &[f64]) = (view(y.0, y.1)?, view(p.0, p.1)?, view(w.0, w.1)?);
    same_len(y.len(), p.len(), "y and p")?;
    same_len(w.len(), p.len(), "weights and p")?;
    let [a, b, c] = detach_par(py, || groups::calibration_bins(y, p, w, &inner_edges));
    Ok((a, b, c))
}

/// Permutation-test count for the split statistic `2·Σ_group s − total >= threshold` over groups of size `k`:
/// every combination when `trials` is `None` (exact), else `trials` seeded random groups.
#[pyfunction]
#[pyo3(signature = (s, k, total, threshold, trials=None, seed=0))]
fn split_permutation_count(
    py: Python<'_>,
    s: Vec<f64>,
    k: usize,
    total: f64,
    threshold: f64,
    trials: Option<usize>,
    seed: u64,
) -> PyResult<u64> {
    if k > s.len() {
        return Err(PyValueError::new_err("group larger than the items"));
    }
    Ok(detach_par(py, || match trials {
        None => permutation::exact_count(&s, k, total, threshold),
        Some(t) => permutation::random_count(&s, k, total, threshold, t, seed),
    }))
}

/// Agreement within each group of answer ids: `(unanimous, equal pairs, pairs, modal count, mode)` per group.
#[pyfunction]
fn group_stats(py: Python<'_>, groups: Vec<Vec<u32>>) -> Vec<(bool, u64, u64, u64, u32)> {
    detach_par(py, || {
        groups
            .par_iter()
            .with_min_len(64)
            .map(|g| {
                let s = groups::group_stats(g);
                (s.unanimous, s.equal_pairs, s.pairs, s.modal_count, s.mode)
            })
            .collect()
    })
}

/// Per row of numbers (read directly from the Python sequences), how many values lie strictly below the row's
/// threshold; `None` if any value or threshold is NaN or infinite.
#[pyfunction]
fn count_below(
    py: Python<'_>,
    rows: Vec<Vec<f64>>,
    thresholds: Vec<f64>,
) -> PyResult<Option<Vec<u64>>> {
    same_len(rows.len(), thresholds.len(), "rows and thresholds")?;
    Ok(detach_par(py, || groups::count_below(&rows, &thresholds)))
}

/// Per-row statistics of ragged rows of numbers (each row a sequence of floats, read directly from the Python
/// objects): `(NumPy sum, min, max, count > 0)` per row, or `None` if a value is NaN or infinite. Rows that are
/// not sequences of numbers raise `TypeError` (the caller falls back to its Python path).
#[pyfunction]
fn ragged_stats(py: Python<'_>, rows: Vec<Vec<f64>>) -> Option<Vec<(f64, f64, f64, u64)>> {
    detach_par(py, || {
        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        Some(
            rows.par_iter()
                .with_min_len(256)
                .map(|r| groups::row_stats(r))
                .collect(),
        )
    })
}

fn check_players(rows: &[(usize, usize, f64)], m: usize) -> PyResult<()> {
    if rows.iter().any(|&(a, b, _)| a >= m || b >= m) {
        return Err(PyValueError::new_err("player index out of range"));
    }
    Ok(())
}

/// Sequential Elo ratings of `m` players from `(a, b, outcome for a)` rows.
#[pyfunction]
fn elo_ratings(
    rows: Vec<(usize, usize, f64)>,
    m: usize,
    k: f64,
    initial: f64,
    scale: f64,
    base: f64,
) -> PyResult<Vec<f64>> {
    check_players(&rows, m)?;
    Ok(agreement::elo(&rows, m, k, initial, scale, base))
}

/// Bradley–Terry win matrix (m × m, row-major) from `(a, b, outcome for a)` rows.
#[pyfunction]
fn win_matrix(rows: Vec<(usize, usize, f64)>, m: usize) -> PyResult<Vec<f64>> {
    check_players(&rows, m)?;
    Ok(agreement::win_matrix(&rows, m))
}

/// CIDEr-D per-order totals for each prediction (see `evalsuite_core::text::cider_totals`).
#[pyfunction]
fn cider_totals(
    py: Python<'_>,
    hyps: Vec<Vec<u32>>,
    refs: Vec<Vec<Vec<u32>>>,
    n: usize,
    sigma: f64,
) -> PyResult<Vec<Vec<f64>>> {
    same_len(hyps.len(), refs.len(), "hyps and refs")?;
    Ok(detach_par(py, || {
        let h: Vec<&[u32]> = hyps.iter().map(|x| x.as_slice()).collect();
        let r: Vec<Vec<&[u32]>> = refs
            .iter()
            .map(|rs| rs.iter().map(|x| x.as_slice()).collect())
            .collect();
        text::cider_totals(&h, &r, n, sigma)
    }))
}

/// CodeBLEU's corpus BLEU statistics `(num[4], den[4], hyp_len, ref_len)`, accumulated in example order.
/// `keyword[w]` marks keyword token ids for the keyword-weighted variant (omit for plain BLEU).
#[pyfunction]
#[pyo3(signature = (hyps, refs, keyword))]
#[allow(clippy::type_complexity)]
fn codebleu_stats(
    py: Python<'_>,
    hyps: Vec<Vec<u32>>,
    refs: Vec<Vec<Vec<u32>>>,
    keyword: Option<Vec<bool>>,
) -> PyResult<(Vec<f64>, Vec<f64>, i64, i64)> {
    same_len(hyps.len(), refs.len(), "hyps and refs")?;
    if let Some(kw) = &keyword {
        let max_id = refs.iter().flatten().flatten().copied().max();
        if max_id.is_some_and(|m| m as usize >= kw.len()) {
            return Err(PyValueError::new_err("keyword must cover every token id"));
        }
    }
    Ok(detach_par(py, || {
        let per: Vec<_> = hyps
            .par_iter()
            .zip(refs.par_iter())
            .with_min_len(MIN_PER_TASK)
            .map(|(h, rs)| {
                let rr: Vec<&[u32]> = rs.iter().map(|r| r.as_slice()).collect();
                text::codebleu_example(h, &rr, keyword.as_deref())
            })
            .collect();
        let (mut num, mut den) = (vec![0.0f64; 4], vec![0.0f64; 4]);
        let (mut hl, mut rl) = (0i64, 0i64);
        for (terms, h, r) in per {
            for (n, ts) in terms.iter().enumerate() {
                for &(a, b) in ts {
                    num[n] += a;
                    den[n] += b;
                }
            }
            hl += h;
            rl += r;
        }
        (num, den, hl, rl)
    }))
}

/// `(distinct n-grams, total n-grams)` over all sequences.
#[pyfunction]
fn distinct_ngrams(py: Python<'_>, seqs: Vec<Vec<u32>>, n: usize) -> (u64, u64) {
    detach_par(py, || {
        let s: Vec<&[u32]> = seqs.iter().map(|x| x.as_slice()).collect();
        text::distinct_ngrams(&s, n)
    })
}

/// Number of threads the core uses.
#[pyfunction]
fn num_threads() -> usize {
    match POOL.read().ok().and_then(|g| g.clone()) {
        Some(p) => p.current_num_threads(),
        None => rayon::current_num_threads(),
    }
}

/// Use `n` worker threads from now on (0: back to one per usable CPU).
#[pyfunction]
fn set_num_threads(n: usize) -> PyResult<usize> {
    let pool = if n == 0 {
        None
    } else {
        Some(Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("evalsuite-{i}"))
                .build()
                .map_err(|e| PyValueError::new_err(format!("could not start {n} threads: {e}")))?,
        ))
    };
    *POOL
        .write()
        .map_err(|_| PyValueError::new_err("thread pool lock poisoned"))? = pool;
    Ok(num_threads())
}

/// Ranked-retrieval scores per query (precision / recall / hit rate @k, MRR, AP, NDCG) straight from the
/// Python objects: the judgements and rankings are validated and looked up with Python's own `dict` / `set`
/// semantics (hash and `==`), without the interpreter loop. Returns `(validation error, per-query scores,
/// queries without relevant documents)`; arithmetic follows the Python code operation by operation (Python's
/// `sum()` included), so the scores are bit-identical.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn retrieval_scores(
    py: Python<'_>,
    kind: &str,
    relevant: Vec<Bound<'_, PyAny>>,
    retrieved: Vec<Bound<'_, PyAny>>,
    k: Option<usize>,
    exponential: bool,
) -> PyResult<(Option<String>, Vec<f64>, Vec<usize>)> {
    use pyo3::types::{PyBytes as Bytes, PyDict, PyFloat, PySet, PyString};
    if relevant.len() != retrieved.len() {
        return Ok((
            Some(format!(
                "relevant and retrieved must have one entry per query. Received {} and {}.",
                relevant.len(),
                retrieved.len()
            )),
            vec![],
            vec![],
        ));
    }
    let mapping = py.import("collections.abc")?.getattr("Mapping")?;
    let generic = py.import("numpy")?.getattr("generic")?;
    let float = py.import("builtins")?.getattr("float")?;
    let mut queries: Vec<(Bound<'_, PyDict>, Vec<Bound<'_, PyAny>>)> =
        Vec::with_capacity(relevant.len());
    for (i, (r, d)) in relevant.iter().zip(&retrieved).enumerate() {
        let judged = PyDict::new(py);
        if r.is_instance(&mapping)? {
            for item in r.call_method0("items")?.try_iter()? {
                let (key, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                let g: f64 = float.call1((&v,))?.cast_into::<PyFloat>()?.value();
                if !g.is_finite() || g < 0.0 {
                    return Ok((
                        Some(format!(
                            "relevant[{i}]: relevance grades must be finite and >= 0; got {} for {}.",
                            v.repr()?,
                            key.repr()?
                        )),
                        vec![],
                        vec![],
                    ));
                }
                if g > 0.0 {
                    judged.set_item(key, g)?;
                }
            }
        } else if r.is_instance_of::<PyString>() || r.is_instance_of::<Bytes>() {
            return Ok((
                Some(format!(
                    "relevant[{i}] must be a set, list or mapping of relevant ids, not a string."
                )),
                vec![],
                vec![],
            ));
        } else {
            for key in r.try_iter()? {
                judged.set_item(key?, 1.0)?;
            }
        }
        if d.is_instance_of::<PyString>()
            || d.is_instance_of::<Bytes>()
            || !d.hasattr("__iter__")?
        {
            return Ok((
                Some(format!("retrieved[{i}] must be a ranked list of ids.")),
                vec![],
                vec![],
            ));
        }
        let ranking: Vec<Bound<'_, PyAny>> = d.try_iter()?.collect::<PyResult<_>>()?;
        let seen = PySet::empty(py)?;
        for x in &ranking {
            if x.is_instance(&generic)? {
                seen.add(x.call_method0("item")?)?;
            } else {
                seen.add(x)?;
            }
        }
        if seen.len() != ranking.len() {
            return Ok((
                Some(format!("retrieved[{i}] lists the same id more than once.")),
                vec![],
                vec![],
            ));
        }
        queries.push((judged, ranking));
    }
    let empty: Vec<usize> = queries
        .iter()
        .enumerate()
        .filter(|(_, q)| q.0.is_empty())
        .map(|(i, _)| i)
        .collect();
    let needs_relevant = matches!(kind, "recall" | "map" | "ndcg");
    if needs_relevant && !empty.is_empty() {
        return Ok((None, vec![], empty));
    }
    let mut scores = Vec::with_capacity(queries.len());
    for (rel, run) in &queries {
        let top = match k {
            Some(k) => &run[..k.min(run.len())],
            None => &run[..],
        };
        let score = match kind {
            "precision" | "recall" | "hit" => {
                let mut hits = 0usize;
                for x in top {
                    hits += usize::from(rel.contains(x)?);
                }
                match kind {
                    "precision" => hits as f64 / k.unwrap_or(1) as f64,
                    "recall" => hits as f64 / rel.len() as f64,
                    _ => f64::from(u8::from(hits > 0)),
                }
            }
            "mrr" => {
                let mut rr = 0.0;
                for (i, x) in top.iter().enumerate() {
                    if rel.contains(x)? {
                        rr = 1.0 / (i + 1) as f64;
                        break;
                    }
                }
                rr
            }
            "map" => {
                let (mut hits, mut total) = (0usize, 0.0f64);
                for (i, x) in top.iter().enumerate() {
                    if rel.contains(x)? {
                        hits += 1;
                        total += hits as f64 / (i + 1) as f64;
                    }
                }
                total / rel.len() as f64
            }
            "ndcg" => {
                let g = |x: f64| if exponential { 2.0f64.powf(x) - 1.0 } else { x };
                let mut dcg = text::PySum::new();
                for (i, x) in top.iter().enumerate() {
                    let grade = match rel.get_item(x)? {
                        Some(v) => v.extract::<f64>()?,
                        None => 0.0,
                    };
                    dcg.add(g(grade) / ((i + 2) as f64).log2());
                }
                let mut ideal: Vec<f64> = rel
                    .values()
                    .iter()
                    .map(|v| v.extract::<f64>())
                    .collect::<PyResult<_>>()?;
                // `sorted(..., reverse=True)` is stable; equal grades are interchangeable here.
                ideal.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                if let Some(k) = k {
                    ideal.truncate(k);
                }
                let mut idcg = text::PySum::new();
                for (i, x) in ideal.iter().enumerate() {
                    idcg.add(g(*x) / ((i + 2) as f64).log2());
                }
                dcg.value() / idcg.value()
            }
            _ => return Err(PyValueError::new_err("unknown retrieval metric")),
        };
        scores.push(score);
    }
    Ok((None, scores, empty))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // EVALSUITE_NUM_THREADS caps the worker threads (default: one per CPU core). Read once, at import.
    if let Some(n) = std::env::var("EVALSUITE_NUM_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        && n > 0
        && let Ok(p) = rayon::ThreadPoolBuilder::new().num_threads(n).build()
        && let Ok(mut g) = POOL.write()
    {
        *g = Some(Arc::new(p));
    }
    // The Python form of the version: Cargo's 3.1.0-alpha.1 is 3.1.0a1 (PEP 440).
    let version = env!("CARGO_PKG_VERSION")
        .replace("-alpha.", "a")
        .replace("-beta.", "b")
        .replace("-rc.", "rc");
    m.add("__version__", version)?;
    m.add_function(wrap_pyfunction!(concordance, m)?)?;
    m.add_function(wrap_pyfunction!(concordance_resamples, m)?)?;
    m.add_function(wrap_pyfunction!(bleu_stats, m)?)?;
    m.add_function(wrap_pyfunction!(self_bleu_stats, m)?)?;
    m.add_function(wrap_pyfunction!(ter_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(levenshtein_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(list_binary_counts, m)?)?;
    m.add_function(wrap_pyfunction!(list_regression_sums, m)?)?;
    m.add_function(wrap_pyfunction!(ngram_overlaps, m)?)?;
    m.add_function(wrap_pyfunction!(lcs_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(rouge_lsum_hits, m)?)?;
    m.add_function(wrap_pyfunction!(chrf_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(chrf_f, m)?)?;
    m.add_function(wrap_pyfunction!(meteor_scores, m)?)?;
    m.add_function(wrap_pyfunction!(coco_match, m)?)?;
    m.add_function(wrap_pyfunction!(coco_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(code_counts, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_indices, m)?)?;
    m.add_function(wrap_pyfunction!(curve_scores, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_curves, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_regression, m)?)?;
    m.add_function(wrap_pyfunction!(leave_group_out_curves, m)?)?;
    m.add_function(wrap_pyfunction!(delong_ranks, m)?)?;
    m.add_function(wrap_pyfunction!(qa_scores, m)?)?;
    m.add_function(wrap_pyfunction!(surface_distances, m)?)?;
    m.add_function(wrap_pyfunction!(calibration_bins, m)?)?;
    m.add_function(wrap_pyfunction!(split_permutation_count, m)?)?;
    m.add_function(wrap_pyfunction!(squad_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(group_stats, m)?)?;
    m.add_function(wrap_pyfunction!(count_below, m)?)?;
    m.add_function(wrap_pyfunction!(elo_ratings, m)?)?;
    m.add_function(wrap_pyfunction!(ragged_stats, m)?)?;
    m.add_function(wrap_pyfunction!(win_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(cider_totals, m)?)?;
    m.add_function(wrap_pyfunction!(codebleu_stats, m)?)?;
    m.add_function(wrap_pyfunction!(distinct_ngrams, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(pava, m)?)?;
    m.add_function(wrap_pyfunction!(kd_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(kd_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(transport_cost, m)?)?;
    m.add_function(wrap_pyfunction!(clopper_pearson, m)?)?;
    m.add_function(wrap_pyfunction!(rankdata, m)?)?;
    m.add_function(wrap_pyfunction!(argsort_f64, m)?)?;
    m.add_function(wrap_pyfunction!(step_adjust, m)?)?;
    m.add_function(wrap_pyfunction!(interp, m)?)?;
    m.add_function(wrap_pyfunction!(threshold_buckets, m)?)?;
    m.add_function(wrap_pyfunction!(betaincinv, m)?)?;
    m.add_function(wrap_pyfunction!(ibeta_parts, m)?)?;
    m.add_function(wrap_pyfunction!(crps_ensemble, m)?)?;
    m.add_function(wrap_pyfunction!(crps_ensemble_mean, m)?)?;
    m.add_function(wrap_pyfunction!(minhash, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval_scores, m)?)?;
    Ok(())
}
