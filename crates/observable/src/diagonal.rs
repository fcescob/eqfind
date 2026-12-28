use eqfind_core::linalg::{QrFactor, lstsq, lstsq_mat, norm, ptp, qr, qr_r, solve_triangular, std, svd, svdvals};
use eqfind_core::{Expr, Mat};
use eqfind_npyrand::Generator;
use rayon::prelude::*;

use crate::observables::{ObservableAlgebra, monomials, recover};
use crate::screen;
use crate::spectrum::{cuts, readout, verified};
use crate::support::{col_max_abs, col_means, col_ptp, comb, frobenius, max_nan, min_nan, triangular_inverse};

pub(crate) fn centered(x: &Mat) -> Mat {
    let (n, d) = x.shape();
    let peak = col_max_abs(x);
    let z = Mat::from_fn(n, d, |i, j| {
        let unit = peak[j];
        x[(i, j)] / if unit.is_nan() { unit } else { unit.max(f64::MIN_POSITIVE) }
    });
    let center = col_means(&z);
    let range = col_ptp(&z);
    Mat::from_fn(n, d, |i, j| (z[(i, j)] - center[j]) / range[j])
}

pub(crate) fn whiten(centered: &Mat, order: usize) -> Option<Mat> {
    let (mut q, r) = qr(&monomials(centered, order));
    let width = r.rows();
    let smallest = min_nan((0..width).map(|i| r[(i, i)].abs()));
    let largest = max_nan(r.as_slice().iter().map(|v| v.abs()));
    if smallest <= 1e-10 * largest {
        return None;
    }
    q.scale((q.rows() as f64).sqrt());
    Some(q)
}

fn multiply(a: &Mat, b: &Mat) -> Mat {
    let (na, nb) = (a.cols(), b.cols());
    let mut out = Mat::zeros(a.rows(), na * nb);
    for ((row, u), v) in out.as_mut_slice().chunks_exact_mut(na * nb).zip(a.row_iter()).zip(b.row_iter()) {
        for (chunk, &ui) in row.chunks_exact_mut(nb).zip(u) {
            chunk.iter_mut().zip(v).for_each(|(o, &vj)| *o = ui * vj);
        }
    }
    out
}

fn fit(l: &Mat, y: &[f64]) -> Option<Vec<f64>> {
    let width = l.cols();
    let factor = QrFactor::new(l);
    let triangle = factor.r();
    let conditioned = triangular_inverse(&triangle).is_some_and(|inverse| 1. / frobenius(&inverse) >= 1e-5 * frobenius(&triangle));
    let residual = |coef: &[f64]| norm(&l.matvec(coef).iter().zip(y).map(|(f, v)| f - v).collect::<Vec<_>>());
    if conditioned {
        let mut rotated = y.to_vec();
        factor.apply_qt(&mut rotated);
        if let Ok(coef) = solve_triangular(&triangle, &rotated[..width], false, false) {
            let miss = residual(&coef);
            if miss > 1e-7 * norm(y) {
                return None;
            }
            if miss <= 1e-9 * norm(y) {
                return Some(coef);
            }
        }
    }
    let solution = lstsq(l, y, Some(1e-10)).ok()?;
    if solution.rank != width {
        return None;
    }
    (residual(&solution.x) <= 1e-8 * norm(y)).then_some(solution.x)
}

fn linear(a: &Mat, b: &Mat, y: &[f64]) -> Option<Mat> {
    let width = a.cols() * b.cols();
    let check = y.len().min(width + 24);
    let l = multiply(a, b);
    let stacked = Mat::from_fn(check, width + 1, |i, j| if j < width { l[(i, j)] } else { y[i] });
    if qr_r(&stacked)[(width, width)].abs() > 1e-8 * norm(&y[..check]) {
        return None;
    }
    Some(Mat::from_vec(a.cols(), b.cols(), fit(&l, y)?))
}

struct Section {
    left: Mat,
    right: Mat,
    matrix: Mat,
    rank: usize,
}

fn section(x: &Mat, y: &[f64], axes: &[Vec<usize>; 2], order: usize) -> Option<Section> {
    let left = centered(&x.select_cols(&axes[0]));
    let right = centered(&x.select_cols(&axes[1]));
    if comb(left.cols() + order, order) * comb(right.cols() + order, order) + 12 > y.len() {
        return None;
    }
    if screen::outside_product(&left, &right, order, y) {
        return None;
    }
    let (a, b) = (whiten(&left, order), whiten(&right, order));
    let (a, b) = (a?, b?);
    let c = linear(&a, &b, y)?;
    let singular = svdvals(&c).ok()?;
    let rank = singular.iter().filter(|s| **s > singular[0] * 1e-10).count();
    Some(Section { left: a, right: b, matrix: c, rank })
}

fn section_flag(a: &Mat, c: &Mat, rank: usize) -> Option<ObservableAlgebra> {
    let decomposition = svd(&c.slice_rows(1, c.rows())).ok()?;
    let s = &decomposition.s;
    if rank > 1 && s[rank - 2] < 1e-10 * s[0] {
        return None;
    }
    if s.len() >= rank && s[rank - 1] > 1e-8 * s[0] {
        return None;
    }
    let u = &decomposition.u;
    let frame = Mat::from_fn(u.rows(), rank - 1, |i, j| u[(i, j)]);
    let sections = Mat::from_fn(a.rows(), a.cols() - 1, |i, j| a[(i, j + 1)]);
    recover(&sections.matmul(&frame), 1e-7)
}

fn decode(section: &Section, axes: &[Vec<usize>; 2], x: &Mat) -> Option<Expr> {
    let first = section_flag(&section.left, &section.matrix, section.rank)?;
    let second = section_flag(&section.right, &section.matrix.t(), section.rank)?;
    let left = lstsq_mat(&first.basis, &section.left, Some(1e-11)).ok()?.x;
    let right = lstsq_mat(&second.basis, &section.right, Some(1e-11)).ok()?.x;
    let coupling = left.matmul(&section.matrix).matmul(&right.t());
    let settings = [x.select_cols(&axes[0]), x.select_cols(&axes[1])];
    readout(axes, &settings, [&first, &second], &coupling, 2e-7)
}

enum Step {
    Next,
    Done(Option<Expr>),
}

pub(crate) fn learn(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if y.len() != n || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    if !(4..=8).contains(&d) || n < 120 || ptp(y) == 0. || col_ptp(x).contains(&0.) {
        return None;
    }
    let mut fit = Generator::new(8149).permutation(n);
    fit.truncate(512.min(7 * n / 8));
    let xf = x.select_rows(&fit);
    let t: Vec<f64> = fit.iter().map(|&i| y[i]).collect();
    if std(&t) == 0. || col_ptp(&xf).contains(&0.) {
        return None;
    }
    let rows = xf.rows();
    let all = cuts(d);
    for k in [2usize, 3, 4] {
        let possible: Vec<[Vec<usize>; 2]> =
            all.iter().filter(|(l, r)| comb(l.len() + k, k) * comb(r.len() + k, k) + 12 <= rows).map(|(l, r)| [l.clone(), r.clone()]).collect();
        if possible.is_empty() {
            continue;
        }
        if possible.len() > 1 && (comb(d + 2 * k, d) as f64) < 0.75 * rows as f64 && screen::outside(&xf, &t, 2 * k) {
            continue;
        }
        let attempt = |axes: &[Vec<usize>; 2]| {
            let Some(found) = section(&xf, &t, axes, k) else { return Step::Next };
            if !(3..=16).contains(&found.rank) {
                return Step::Next;
            }
            let Some(expression) = decode(&found, axes, &xf) else { return Step::Next };
            if !verified(&expression, x, y) {
                return Step::Done(None);
            }
            Step::Done(Some(expression))
        };
        if let Some(Step::Done(result)) = possible.par_iter().map(attempt).find_first(|s| matches!(s, Step::Done(_))) {
            return result;
        }
    }
    None
}
