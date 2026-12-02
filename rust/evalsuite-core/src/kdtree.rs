//! Exact nearest-neighbour search and fixed-radius pairs with a k-d tree.
//!
//! Port of `evalsuite._spatial` (the Python reference): squared distances are accumulated over the axes in
//! order (axis 0 first) and the square root is taken at the end, so every distance is bit-identical to the
//! Python one. Ties in the nearest search go to the smallest point index; pairs are `i < j` with
//! `sqrt(d²) <= r`, sorted.

use rayon::prelude::*;

const LEAF: usize = 16;

enum Node {
    Leaf {
        start: usize,
        end: usize,
    },
    Split {
        axis: usize,
        value: f64,
        left: Box<Node>,
        right: Box<Node>,
    },
}

pub struct KdTree<'a> {
    data: &'a [f64],
    dim: usize,
    idx: Vec<usize>,
    root: Node,
}

#[inline]
fn d2(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for k in 0..a.len() {
        let t = a[k] - b[k];
        s += t * t;
    }
    s
}

impl<'a> KdTree<'a> {
    /// Build over `n = data.len() / dim` points stored row by row.
    pub fn new(data: &'a [f64], dim: usize) -> Self {
        let n = if dim == 0 { 0 } else { data.len() / dim };
        let mut idx: Vec<usize> = (0..n).collect();
        let root = Self::build(data, dim, &mut idx, 0, n);
        KdTree {
            data,
            dim,
            idx,
            root,
        }
    }

    fn point(data: &[f64], dim: usize, i: usize) -> &[f64] {
        &data[i * dim..(i + 1) * dim]
    }

    fn build(data: &[f64], dim: usize, idx: &mut [usize], start: usize, end: usize) -> Node {
        if end - start <= LEAF || dim == 0 {
            return Node::Leaf { start, end };
        }
        // split the widest axis at its median
        let mut axis = 0;
        let mut widest = -1.0;
        for k in 0..dim {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &i in &idx[start..end] {
                let v = data[i * dim + k];
                lo = lo.min(v);
                hi = hi.max(v);
            }
            if hi - lo > widest {
                widest = hi - lo;
                axis = k;
            }
        }
        if widest <= 0.0 {
            return Node::Leaf { start, end };
        }
        let mid = start + (end - start) / 2;
        idx[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            data[a * dim + axis].total_cmp(&data[b * dim + axis])
        });
        let value = data[idx[mid] * dim + axis];
        let left = Box::new(Self::build(data, dim, idx, start, mid));
        let right = Box::new(Self::build(data, dim, idx, mid, end));
        Node::Split {
            axis,
            value,
            left,
            right,
        }
    }

    fn nearest_in(&self, node: &Node, q: &[f64], best: &mut (f64, usize)) {
        match node {
            Node::Leaf { start, end } => {
                for &i in &self.idx[*start..*end] {
                    let d = d2(q, Self::point(self.data, self.dim, i));
                    if d < best.0 || (d == best.0 && i < best.1) {
                        *best = (d, i);
                    }
                }
            }
            Node::Split {
                axis,
                value,
                left,
                right,
            } => {
                let diff = q[*axis] - value;
                let (near, far) = if diff < 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                self.nearest_in(near, q, best);
                // points on the far side are at least |diff| away along this axis (equal distances still
                // visited, for the smallest-index tie-break)
                if diff * diff <= best.0 {
                    self.nearest_in(far, q, best);
                }
            }
        }
    }

    /// Distance to and index of the nearest point (smallest index among ties).
    pub fn nearest(&self, q: &[f64]) -> (f64, usize) {
        let mut best = (f64::INFINITY, usize::MAX);
        self.nearest_in(&self.root, q, &mut best);
        (best.0.sqrt(), best.1)
    }

    fn within_in(&self, node: &Node, q: &[f64], r: f64, out: &mut Vec<usize>) {
        match node {
            Node::Leaf { start, end } => {
                for &i in &self.idx[*start..*end] {
                    if d2(q, Self::point(self.data, self.dim, i)).sqrt() <= r {
                        out.push(i);
                    }
                }
            }
            Node::Split {
                axis,
                value,
                left,
                right,
            } => {
                let diff = q[*axis] - value;
                if diff <= r {
                    self.within_in(left, q, r, out);
                }
                if diff >= -r {
                    self.within_in(right, q, r, out);
                }
            }
        }
    }

    /// Indices of every point within distance `r` of `q`.
    pub fn within(&self, q: &[f64], r: f64) -> Vec<usize> {
        let mut out = Vec::new();
        self.within_in(&self.root, q, r, &mut out);
        out
    }
}

/// For each query row, the distance to and index of its nearest data row.
pub fn nearest(data: &[f64], queries: &[f64], dim: usize) -> (Vec<f64>, Vec<u64>) {
    let tree = KdTree::new(data, dim);
    let nq = if dim == 0 { 0 } else { queries.len() / dim };
    let res: Vec<(f64, usize)> = (0..nq)
        .into_par_iter()
        .map(|i| tree.nearest(&queries[i * dim..(i + 1) * dim]))
        .collect();
    (
        res.iter().map(|r| r.0).collect(),
        res.iter().map(|r| r.1 as u64).collect(),
    )
}

/// Every pair `i < j` of rows within distance `r`, sorted.
pub fn pairs_within(data: &[f64], dim: usize, r: f64) -> Vec<(u64, u64)> {
    let tree = KdTree::new(data, dim);
    let n = if dim == 0 { 0 } else { data.len() / dim };
    let mut out: Vec<(u64, u64)> = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let mut js = tree.within(&data[i * dim..(i + 1) * dim], r);
            js.retain(|&j| j > i);
            js.into_iter().map(move |j| (i as u64, j as u64))
        })
        .collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_brute_force() {
        let mut s: u64 = 7;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 10.0).round() / 10.0
        };
        let dim = 3;
        let data: Vec<f64> = (0..600 * dim).map(|_| rnd()).collect();
        let qs: Vec<f64> = (0..200 * dim).map(|_| rnd()).collect();
        let (d, ix) = nearest(&data, &qs, dim);
        for q in 0..200 {
            let mut best = (f64::INFINITY, usize::MAX);
            for i in 0..600 {
                let v = d2(&qs[q * dim..(q + 1) * dim], &data[i * dim..(i + 1) * dim]);
                if v < best.0 {
                    best = (v, i);
                }
            }
            assert_eq!(d[q], best.0.sqrt());
            assert_eq!(ix[q], best.1 as u64);
        }
        let p = pairs_within(&data, dim, 0.35);
        let mut brute = Vec::new();
        for i in 0..600 {
            for j in i + 1..600 {
                if d2(&data[i * dim..(i + 1) * dim], &data[j * dim..(j + 1) * dim]).sqrt() <= 0.35 {
                    brute.push((i as u64, j as u64));
                }
            }
        }
        assert_eq!(p, brute);
    }
}
