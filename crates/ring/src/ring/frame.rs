use std::sync::Arc;

use eqfind_core::Mat;
use eqfind_core::linalg::{self, dot};

use super::letters::Letter;
use crate::observables::{monomial_plan, monomial_row, words};

#[inline]
pub(crate) fn norm2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn column_means(m: &Mat) -> Vec<f64> {
    let mut sum = vec![0.; m.cols()];
    for row in m.row_iter() {
        for (s, &v) in sum.iter_mut().zip(row) {
            *s += v;
        }
    }
    let n = m.rows() as f64;
    sum.iter_mut().for_each(|s| *s /= n);
    sum
}

pub(crate) fn block_width(m: usize, degree: usize) -> usize {
    if degree == 1 { m } else { m + m * (m + 1) / 2 }
}

pub(super) fn frame(x: &Mat, nodes: &[Arc<Letter>], theta: &[f64]) -> Option<Mat> {
    let (n, d) = x.shape();
    let mut z = Mat::zeros(n, d + nodes.len());
    for i in 0..n {
        z.row_mut(i)[..d].copy_from_slice(x.row(i));
    }
    let mut start = 0;
    let mut arg = vec![0.; n];
    let mut block = Vec::new();
    for (k, node) in nodes.iter().enumerate() {
        let m = d + k;
        let width = block_width(m, node.degree);
        let p = &theta[start..start + node.initial.len()];
        let offset = if node.kind.bias() { p[p.len() - 1] } else { 0. };
        if node.degree == 1 {
            for (i, a) in arg.iter_mut().enumerate() {
                let v = &z.row(i)[..m];
                let mut s = 0.;
                for j in 0..m {
                    s += (v[j] - node.center[j]) * p[j];
                }
                *a = s + offset;
            }
        } else {
            let plan = monomial_plan(m, 2);
            block.resize(width + 1, 0.);
            for (i, a) in arg.iter_mut().enumerate() {
                monomial_row(&plan, &z.row(i)[..m], &mut block);
                let mut s = 0.;
                for j in 0..width {
                    s += (block[j + 1] - node.center[j]) * p[j];
                }
                *a = s + offset;
            }
        }
        if !arg.iter().all(|v| v.is_finite()) || !node.kind.admits(&arg) {
            return None;
        }
        for (i, &a) in arg.iter().enumerate() {
            z[(i, m)] = node.kind.value(a);
        }
        start += node.initial.len();
    }
    Some(z)
}

pub(super) fn terms(d: usize, depth: usize, degree: usize) -> Vec<Vec<usize>> {
    let mut base = words(d, if degree == 3 { 2 } else { 1 });
    if depth == 0 {
        return base;
    }
    if degree == 0 {
        return vec![vec![], vec![d + depth - 1]];
    }
    for j in d..d + depth {
        base.push(vec![j]);
        if degree != 1 {
            base.extend((0..j).map(|i| vec![i, j]));
        }
    }
    base
}

pub(super) fn features(z: &Mat, terms: &[Vec<usize>]) -> Mat {
    let mut f = Mat::zeros(z.rows(), terms.len());
    for i in 0..z.rows() {
        let (row, out) = (z.row(i), f.row_mut(i));
        for (o, w) in out.iter_mut().zip(terms) {
            *o = match w.as_slice() {
                [] => 1.,
                [a] => row[*a],
                [a, b] => row[*a] * row[*b],
                _ => unreachable!("readout words have at most two letters"),
            };
        }
    }
    f
}

#[derive(Clone, Debug)]
pub(super) struct Profile {
    pub residual: Vec<f64>,
    pub weights: Vec<f64>,
    pub basis: Mat,
    pub inverse: Mat,
    pub margin: f64,
}

pub(super) fn profile(f: &Mat, t: &[f64]) -> Option<Profile> {
    let (n, m) = f.shape();
    let mut norms = vec![0.; m];
    for row in f.row_iter() {
        for (s, &v) in norms.iter_mut().zip(row) {
            *s += v * v;
        }
    }
    norms.iter_mut().for_each(|s| *s = s.sqrt());
    if m == 0 || norms.iter().any(|&v| !v.is_finite() || v < 1e-12) {
        return None;
    }
    let mut scaled = f.clone();
    for i in 0..n {
        for (v, &s) in scaled.row_mut(i).iter_mut().zip(&norms) {
            *v /= s;
        }
    }
    let svd = linalg::svd(&scaled).ok()?;
    let k = svd.s.iter().filter(|&&s| s > 1e-10 * svd.s[0]).count();
    if k == 0 {
        return None;
    }
    let keep: Vec<usize> = (0..k).collect();
    let basis = svd.u.select_cols(&keep);
    let inverse = Mat::from_fn(m, k, |i, j| svd.vt[(j, i)] / svd.s[j] / norms[i]);
    let a = basis.tmatvec(t);
    let mut residual = basis.matvec(&a);
    residual.iter_mut().zip(t).for_each(|(r, &v)| *r -= v);
    let weights = inverse.matvec(&a);
    Some(Profile { residual, weights, basis, inverse, margin: svd.s[k - 1] / svd.s[0] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms_grow_with_depth_and_degree() {
        assert_eq!(terms(2, 0, 1), [vec![], vec![0], vec![1]]);
        assert_eq!(terms(2, 0, 3).len(), 6);
        assert_eq!(terms(2, 2, 0), [vec![], vec![3]]);
        assert_eq!(terms(2, 2, 1), [vec![], vec![0], vec![1], vec![2], vec![3]]);
        assert_eq!(terms(2, 2, 2), [vec![], vec![0], vec![1], vec![2], vec![0, 2], vec![1, 2], vec![3], vec![0, 3], vec![1, 3], vec![2, 3]]);
        assert_eq!(terms(2, 1, 3).len(), 6 + 3);
    }

    #[test]
    fn profile_drops_dependent_columns() {
        let f = Mat::from_fn(12, 3, |i, j| match j {
            0 => 1.,
            1 => i as f64,
            _ => 2. * i as f64 + 1.,
        });
        let t: Vec<f64> = (0..12).map(|i| 0.5 - 0.25 * i as f64).collect();
        let p = profile(&f, &t).unwrap();
        assert_eq!(p.basis.cols(), 2);
        assert!(norm2(&p.residual) < 1e-12);
        let back = f.matvec(&p.weights);
        assert!(back.iter().zip(&t).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(p.margin > 1e-10);
    }
}
