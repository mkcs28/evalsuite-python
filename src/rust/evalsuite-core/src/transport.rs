//! Exact optimal transport cost (earth mover's distance) by successive shortest paths with node potentials.
//!
//! A step-for-step port of `evalsuite._spatial.transport_cost`, the Python reference: the same Dijkstra order
//! (first index among equal distances), the same floating-point operations in the same order, and sequential
//! sums, so the cost is bit-identical to the Python one.

/// First index of the smallest value (like `numpy.argmin`), treating entries with `done` set as +∞.
fn argmin_open(v: &[f64], done: &[bool]) -> (usize, f64) {
    let mut best = 0usize;
    let mut bv = if done[0] { f64::INFINITY } else { v[0] };
    for k in 1..v.len() {
        let x = if done[k] { f64::INFINITY } else { v[k] };
        if x < bv {
            bv = x;
            best = k;
        }
    }
    (best, bv)
}

/// Minimum cost of moving mass `a` (n) onto `b` (m), `cost` row-major n × m, with Σa = Σb.
pub fn transport_cost(a: &[f64], b: &[f64], cost: &[f64]) -> f64 {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return 0.0;
    }
    let c = |i: usize, j: usize| cost[i * m + j];
    let mut sup = a.to_vec();
    let mut dem = b.to_vec();
    let total: f64 = sup.iter().fold(0.0, |s, &x| s + x);
    let tol = 1e-15 * total.max(1.0);
    let mut flow = vec![0.0f64; n * m];
    let mut pot_s = vec![0.0f64; n];
    let mut pot_d: Vec<f64> = (0..m)
        .map(|j| (0..n).map(|i| c(i, j)).fold(f64::INFINITY, f64::min))
        .collect();
    let mut dist_s = vec![0.0f64; n];
    let mut dist_d = vec![0.0f64; m];
    let mut prev_d = vec![usize::MAX; m];
    let mut prev_s = vec![usize::MAX; n];
    let mut done_s = vec![false; n];
    let mut done_d = vec![false; m];
    for _ in 0..(4 * (n + m) + 10) {
        if !sup.iter().any(|&s| s > tol) {
            break;
        }
        for i in 0..n {
            dist_s[i] = if sup[i] > tol { 0.0 } else { f64::INFINITY };
            prev_s[i] = usize::MAX;
            done_s[i] = false;
        }
        for j in 0..m {
            dist_d[j] = f64::INFINITY;
            prev_d[j] = usize::MAX;
            done_d[j] = false;
        }
        loop {
            let (i, di) = argmin_open(&dist_s, &done_s);
            let (j, dj) = argmin_open(&dist_d, &done_d);
            if di == f64::INFINITY && dj == f64::INFINITY {
                break;
            }
            if di <= dj {
                done_s[i] = true;
                for jj in 0..m {
                    let red = c(i, jj) + pot_s[i] - pot_d[jj];
                    let cand = dist_s[i] + red.max(0.0);
                    if !done_d[jj] && cand < dist_d[jj] {
                        dist_d[jj] = cand;
                        prev_d[jj] = i;
                    }
                }
            } else {
                done_d[j] = true;
                if dem[j] > tol {
                    continue;
                }
                for ii in 0..n {
                    if flow[ii * m + j] > tol && !done_s[ii] {
                        let red = pot_d[j] - c(ii, j) - pot_s[ii];
                        let cand = dist_d[j] + red.max(0.0);
                        if cand < dist_s[ii] {
                            dist_s[ii] = cand;
                            prev_s[ii] = j;
                        }
                    }
                }
            }
        }
        // the nearest demand with room left
        let mut t = usize::MAX;
        for j in 0..m {
            if dem[j] > tol && dist_d[j].is_finite() && (t == usize::MAX || dist_d[j] < dist_d[t]) {
                t = j;
            }
        }
        if t == usize::MAX {
            break;
        }
        let mut path: Vec<(bool, usize, usize)> = Vec::new();
        let mut j = t;
        let mut amt = dem[t];
        let last_i;
        loop {
            let i = prev_d[j];
            path.push((true, i, j));
            if prev_s[i] == usize::MAX {
                amt = amt.min(sup[i]);
                last_i = i;
                break;
            }
            let j2 = prev_s[i];
            path.push((false, i, j2));
            amt = amt.min(flow[i * m + j2]);
            j = j2;
        }
        for &(fwd, i, jj) in &path {
            if fwd {
                flow[i * m + jj] += amt;
            } else {
                flow[i * m + jj] += -amt;
            }
        }
        sup[last_i] -= amt;
        dem[t] -= amt;
        let cap = dist_d[t];
        for i in 0..n {
            let d = if dist_s[i].is_finite() {
                dist_s[i]
            } else {
                cap
            };
            pot_s[i] += d.min(cap);
        }
        for jj in 0..m {
            let d = if dist_d[jj].is_finite() {
                dist_d[jj]
            } else {
                cap
            };
            pot_d[jj] += d.min(cap);
        }
    }
    let mut s = 0.0;
    for k in 0..n * m {
        s += flow[k] * cost[k];
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_cases() {
        // moving all mass one step: cost 1
        assert_eq!(transport_cost(&[1.0], &[1.0], &[1.0]), 1.0);
        // identity assignment is free
        let c = [0.0, 1.0, 1.0, 0.0];
        assert_eq!(transport_cost(&[0.5, 0.5], &[0.5, 0.5], &c), 0.0);
        // crossing is forced when the diagonal is expensive
        let c = [5.0, 1.0, 1.0, 5.0];
        assert_eq!(transport_cost(&[0.5, 0.5], &[0.5, 0.5], &c), 1.0);
        // split mass
        let c = [1.0, 2.0];
        assert_eq!(transport_cost(&[1.0], &[0.25, 0.75], &c), 0.25 + 1.5);
    }
}
