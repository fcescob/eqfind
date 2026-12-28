//! Regress on the pilot in the original coordinates first, then in log space
//! for fixed-sign products. The caller verifies on all rows in the original units.
use eqfind_core::constants::constant;
use eqfind_core::linalg::{dot, lstsq_gelsy, norm, ptp};
use eqfind_core::{Expr, Mat};

#[derive(Clone, Copy)]
enum Term {
    Linear(usize),
    Product(usize, usize),
    Power(usize),
    LogProduct(usize, usize),
    Inverse(usize),
}

use Term::*;

impl Term {
    fn expr(self) -> Expr {
        match self {
            Linear(i) => Expr::sym(i),
            Product(i, j) => Expr::sym(i) * Expr::sym(j),
            Power(i) => Expr::sym(i).log(),
            LogProduct(i, j) => Expr::sym(i).log() * Expr::sym(j).log(),
            Inverse(i) => Expr::sym(i).recip(),
        }
    }
}

fn envelope(sign: f64, offset: f64, terms: impl Iterator<Item = (Term, f64)>) -> Option<Expr> {
    if !offset.is_finite() || offset.abs() > 600. {
        return None;
    }
    let mut index = Vec::new();
    let mut scale = constant(offset.exp());
    if scale.has_float() {
        let shift = constant(offset);
        if !shift.has_float() {
            scale = Expr::int(1);
            index.push(shift);
        }
    }
    for (term, value) in terms {
        if !value.is_finite() {
            return None;
        }
        if let Power(i) = term {
            scale = scale * Expr::sym(i).pow(&constant(value));
        } else {
            index.push(constant(value) * term.expr());
        }
    }
    let law = scale * Expr::sum(index).exp();
    Some(if sign < 0. { -law } else { law })
}

fn quadratic(axes: &[usize]) -> Vec<Term> {
    let mut terms = Vec::with_capacity(axes.len() * (axes.len() + 3) / 2);
    for (k, &i) in axes.iter().enumerate() {
        terms.push(Linear(i));
        terms.extend(axes[..=k].iter().map(|&j| Product(i, j)));
    }
    terms
}

fn design(x: &Mat, terms: &[Term], extra: usize) -> Option<(Mat, Vec<f64>)> {
    let p = terms.len() + 1;
    let mut a = Mat::zeros(x.rows(), p + extra);
    let mut logs = [0.; MAX_AXES];
    for (r, row) in x.row_iter().enumerate() {
        let out = a.row_mut(r);
        out[0] = 1.;
        for (v, &term) in out[1..].iter_mut().zip(terms) {
            *v = match term {
                Linear(i) => row[i],
                Product(i, j) => row[i] * row[j],
                Power(i) => {
                    logs[i] = row[i].ln();
                    logs[i]
                }
                LogProduct(i, j) => logs[i] * logs[j],
                Inverse(i) => row[i].recip(),
            };
        }
    }
    // Equilibrate before rank detection and support selection; raw coefficients
    // are not comparable when the axes carry different physical units.
    let mut scales = a.col_norms();
    scales.truncate(p);
    if scales.iter().any(|s| !s.is_normal()) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(p + extra) {
        for (v, s) in row.iter_mut().zip(&scales) {
            *v /= s;
        }
    }
    Some((a, scales))
}

// Screen the common affine and quadratic case before building a cubic
// dictionary or taking logs. Only accept small rational coefficients here.
pub(crate) fn polynomial(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if d > MAX_AXES || y.len() < 3 * ((d + 1) * (d + 2) / 2) {
        return None;
    }
    let terms = quadratic(&(0..d).collect::<Vec<_>>());
    let (a, scales) = design(x, &terms, 0)?;
    let fit = lstsq_gelsy(&a, y, Some(1e-8)).ok()?;
    let spread = ptp(y);
    if fit.rank != a.cols() || spread == 0. || a.row_iter().zip(y).any(|(r, t)| (dot(r, &fit.x) - t).abs() > 1e-12 * spread) {
        return None;
    }
    let cutoff = 1e-11 * norm(y);
    let mut parts = Vec::new();
    for (j, &v) in fit.x.iter().enumerate() {
        if v.abs() <= cutoff {
            continue;
        }
        let coeff = constant(v / scales[j]);
        coeff.as_rat()?;
        parts.push(if j == 0 { coeff } else { coeff * terms[j - 1].expr() });
    }
    let law = Expr::sum(parts);
    (!law.is_constant()).then_some(law)
}

fn lifted(x: &Mat, w: &[f64], sign: f64) -> Option<Expr> {
    let axes: Vec<_> = (0..x.cols()).collect();
    let mut terms = quadratic(&axes);
    let positive: Vec<_> = axes.into_iter().filter(|&j| x.col_iter(j).all(|t| t > 0.)).collect();
    for (k, &i) in positive.iter().enumerate() {
        terms.push(Power(i));
        terms.push(Inverse(i));
        terms.extend(positive[..=k].iter().map(|&j| LogProduct(i, j)));
    }
    let p = terms.len() + 1;
    if 2 * p > w.len() {
        return None;
    }
    let (a, scale) = design(x, &terms, 0)?;
    let mut fit = lstsq_gelsy(&a, w, Some(1e-10)).ok()?;
    let spread = ptp(w);
    if fit.rank != p || a.row_iter().zip(w).any(|(row, t)| (dot(row, &fit.x) - t).abs() > 1e-10 * spread) {
        return None;
    }
    let cutoff = 1e-9 * norm(w);
    // Removing a nearly collinear column can expose additional zero weights.
    // Shrink the support until stable, keeping the offset in every solve.
    let mut keep: Vec<_> = (0..p).collect();
    loop {
        let mut weights = fit.x.iter();
        keep.retain(|&j| weights.next().unwrap().abs() > cutoff || j == 0);
        if keep.len() < 2 || keep.len() * 4 > w.len() {
            return None;
        }
        if keep.len() == fit.x.len() {
            break;
        }
        let reduced = a.select_cols(&keep);
        fit = lstsq_gelsy(&reduced, w, Some(1e-10)).ok()?;
        if fit.rank != keep.len() || reduced.row_iter().zip(w).any(|(row, t)| (dot(row, &fit.x) - t).abs() > 1e-11 * spread) {
            return None;
        }
    }
    let intercept = fit.x[0] / scale[0];
    let values = keep[1..].iter().zip(&fit.x[1..]).map(|(&j, v)| (terms[j - 1], v / scale[j]));
    envelope(sign, intercept, values)
}

// Eliminate the linear trend at each Gauss-Newton step for
// w = A beta - log(1 + b z + c z²). Fixing the denominator at the midpoint
// removes the scale ambiguity. Its axis must not also appear in A.
fn quotient(x: &Mat, w: &[f64], sign: f64, axis: usize) -> Option<Expr> {
    let (lo, hi) = x.col_iter(axis).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
    let (mid, half) = ((lo + hi) / 2., (hi - lo) / 2.);
    if !half.is_normal() {
        return None;
    }
    let z: Vec<_> = x.col_iter(axis).map(|v| (v - mid) / half).collect();
    let axes: Vec<_> = (0..x.cols()).filter(|&i| i != axis).collect();
    let terms = quadratic(&axes);
    let p = 1 + terms.len();
    let (mut a, scales) = design(x, &terms, 2)?;
    let mut rhs = vec![0.; w.len()];
    let (mut b, mut c) = (0., 0.);
    let spread = ptp(w);
    let mut last = spread;
    for iteration in 0..14 {
        for (i, &t) in z.iter().enumerate() {
            let q = 1. + t * (b + c * t);
            if q <= 0. {
                return None;
            }
            rhs[i] = w[i] + q.ln();
            a[(i, p)] = -t / q;
            a[(i, p + 1)] = -t * t / q;
        }
        let fit = lstsq_gelsy(&a, &rhs, Some(1e-10)).ok()?;
        if fit.rank != p + 2 || !fit.x.iter().all(|v| v.is_finite()) {
            return None;
        }
        let beta = fit.x;
        // Measure the nonlinear residual at the current denominator, not the
        // predicted residual after an untested tangent step.
        let miss = a.row_iter().zip(&rhs).map(|(r, v)| (dot(&r[..p], &beta[..p]) - v).abs()).fold(0., f64::max);
        if iteration > 0 && miss > last * 0.9 {
            return None;
        }
        if miss <= 1e-12 * spread && beta[p].abs() + beta[p + 1].abs() < 1e-11 {
            // A rounded double root can appear strictly positive. If the
            // discriminant is unresolved at the step tolerance, leave the
            // possible pole to the ordinary rational solver.
            if 4. * c - b * b <= 1e-10 * (1. + b.abs() + c.abs()) {
                return None;
            }
            let leading = c / (half * half);
            let center = mid - half * b / (2. * c);
            let width2 = (1. - b * b / (4. * c)) / leading;
            if !center.is_finite() || !width2.is_normal() || width2 <= 0. {
                return None;
            }
            let center = if center.abs() < 1e-12 * half { Expr::zero() } else { constant(center) };
            let denom = (Expr::sym(axis) - center).powi(2) + constant(width2);
            let weights = (1..p).filter(|&j| beta[j].abs() > 1e-12 * spread).map(|j| (terms[j - 1], beta[j] / scales[j]));
            return Some(envelope(sign, beta[0] / scales[0] - leading.ln(), weights)? / denom);
        }
        let (db, mut dc) = (beta[p], beta[p + 1]);
        if iteration == 0 {
            // At the origin log(1 + b z + c z²) = b z + (c - b²/2) z² + O(z³).
            dc += 0.5 * db * db;
        }
        let mut step = 1.;
        while z.iter().any(|&t| 1. + t * ((b + step * db) + (c + step * dc) * t) <= 0.) {
            step *= 0.5;
            if step < 1. / 64. {
                return None;
            }
        }
        b += step * db;
        c += step * dc;
        last = miss.max(spread * 1e-11);
    }
    None
}

const MAX_AXES: usize = 4;

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() > MAX_AXES || y.len() < 32 || !y.iter().all(|v| v.signum() == y[0].signum() && v.is_normal()) {
        return None;
    }
    let w: Vec<_> = y.iter().map(|v| v.abs().ln()).collect();
    if ptp(&w) <= 1e-8 {
        return None;
    }
    lifted(x, &w, y[0]).or_else(|| (0..x.cols()).find_map(|j| quotient(x, &w, y[0], j)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_double_root_outside_the_sample_is_not_a_positive_width() {
        let x = Mat::from_vec(128, 1, eqfind_npyrand::Generator::new(943).uniform_vec(0.01, 1., 128));
        for shift in [0.3, 1., 2.7] {
            let y: Vec<_> = x.col_iter(0).map(|t| (t + shift).powi(-2)).collect();
            assert!(propose(&x, &y).is_none());
        }
    }
}
