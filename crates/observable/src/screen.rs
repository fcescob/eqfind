use eqfind_core::Mat;
use eqfind_core::linalg::{dot, norm};

use crate::diagonal::{centered, whiten};
use crate::moments::products;
use crate::observables::monomials;
use crate::support::{comb, positive_definite};

const CERTIFIED: f64 = 3.2e-5;

fn certified(mut g: Mat) -> bool {
    let n = g.rows();
    let inverse: Vec<f64> = (0..n).map(|i| 1. / g[(i, i)].sqrt()).collect();
    if !inverse.iter().all(|s| s.is_finite() && *s > 0.) {
        return false;
    }
    for (c, row) in g.as_mut_slice().chunks_exact_mut(n).enumerate() {
        for (entry, other) in row[c + 1..].iter_mut().zip(&inverse[c + 1..]) {
            *entry *= inverse[c] * other;
        }
        row[c] = 1. - CERTIFIED * CERTIFIED;
    }
    positive_definite(g)
}

pub(crate) fn outside(x: &Mat, t: &[f64], order: usize) -> bool {
    let inputs = centered(x);
    let h = monomials(&inputs, order);
    let width = h.cols();
    if x.rows() > width + 1 {
        let stacked = Mat::from_fn(h.rows(), width + 1, |i, j| if j < width { h[(i, j)] } else { t[i] });
        if certified(stacked.gram()) {
            return true;
        }
    }
    let Some(q) = whiten(&inputs, order) else { return true };
    let n = t.len() as f64;
    let coefficients: Vec<f64> = q.tmatvec(t).iter().map(|c| c / n).collect();
    let fitted = q.matvec(&coefficients);
    let residual: Vec<f64> = t.iter().zip(&fitted).map(|(v, f)| v - f).collect();
    norm(&residual) > 1e-7 * norm(t)
}

pub(crate) fn outside_product(left: &Mat, right: &Mat, order: usize, y: &[f64]) -> bool {
    let n = y.len();
    let (high_left, high_right) = (monomials(left, 2 * order), monomials(right, 2 * order));
    let (na, nb) = (comb(left.cols() + order, order), comb(right.cols() + order, order));
    let width = na * nb;
    if n <= width + 1 {
        return false;
    }
    let total = width + 1;
    let moments = high_left.t_matmul(&high_right);
    let (left_pairs, right_pairs) = (products(left.cols(), na), products(right.cols(), nb));
    let mut g = vec![0.; total * total];
    for i1 in 0..na {
        for i2 in i1..na {
            let pairs = moments.row(left_pairs[i1 * na + i2] as usize);
            for j1 in 0..nb {
                let column = &mut g[(i1 * nb + j1) * total + i2 * nb..][..nb];
                let table = &right_pairs[j1 * nb..(j1 + 1) * nb];
                column.iter_mut().zip(table).for_each(|(entry, &at)| *entry = pairs[at as usize]);
            }
        }
    }
    let weighted = Mat::from_fn(n, na, |r, i| high_left[(r, i)] * y[r]);
    for (r, row) in weighted.row_iter().enumerate() {
        let other = &high_right.row(r)[..nb];
        for (i, &value) in row.iter().enumerate() {
            let column = i * nb;
            for (j, &factor) in other.iter().enumerate() {
                g[(column + j) * total + width] += value * factor;
            }
        }
    }
    g[width * total + width] = dot(y, y);
    certified(Mat::from_vec(total, total, g))
}
