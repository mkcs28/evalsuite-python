//! Forecast scores: the empirical CRPS of an ensemble, the same bits as the Python package's `crps`.

use crate::error::{Result, invalid};

/// Mean continuous ranked probability score of ensemble forecasts: for each observation y with members
/// x₁…x_m, E|X − y| − ½E|X − X'| (lower is better). `ensemble` holds one row of members per observation, all
/// of the same length, finite.
///
/// ```
/// let v = evalsuite::forecasting::crps_ensemble(&[1.0, 2.0], &[vec![0.5, 1.5], vec![2.0, 2.0]]).unwrap();
/// assert!((v - 0.125).abs() < 1e-15);
/// ```
pub fn crps_ensemble(y_true: &[f64], ensemble: &[Vec<f64>]) -> Result<f64> {
    if y_true.is_empty() || ensemble.len() != y_true.len() {
        return invalid("ensemble must have one row of members per observation.");
    }
    let m = ensemble[0].len();
    if m == 0 || ensemble.iter().any(|r| r.len() != m) {
        return invalid("every ensemble row must have the same, positive number of members.");
    }
    if y_true
        .iter()
        .chain(ensemble.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return invalid("y_true and the ensemble must be finite.");
    }
    let flat: Vec<f64> = ensemble.iter().flatten().copied().collect();
    let sorted = if m > evalsuite_core::special::NET_MAX {
        let mut s = flat.clone();
        for row in s.chunks_mut(m) {
            row.sort_unstable_by(f64::total_cmp);
        }
        s
    } else {
        Vec::new()
    };
    let per = evalsuite_core::special::crps_ensemble(y_true, &flat, &sorted, m);
    Ok(evalsuite_core::curve::np_sum(&per) / per.len() as f64)
}
