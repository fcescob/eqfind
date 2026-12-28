use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{lstsq, max_abs, norm, ptp};
use eqfind_core::{Columns, Expr, Mat};

use crate::descent::screen::directions;

struct Space {
    basis: Mat,
    terms: Vec<Expr>,
    contrasts: Mat,
    scales: Vec<f64>,
    affine: usize,
}

impl Space {
    fn new(x: &Mat, cols: &Columns) -> Option<Self> {
        let d = x.cols();
        let axes = Expr::inputs(d);
        let mut terms = vec![Expr::one()];
        terms.extend(axes.iter().cloned());
        for (i, u) in axes.iter().enumerate() {
            for v in &axes[..=i] {
                terms.push(u * v);
            }
            if !cols.col(i).contains(&0.) {
                for (j, v) in axes.iter().enumerate() {
                    if j != i {
                        terms.push(v / u);
                    }
                }
            }
        }
        let checks = d + 10;
        let n = terms.len() + checks;
        if n > x.rows() {
            return None;
        }
        let mut basis = Mat::zeros(x.rows(), terms.len());
        for (j, t) in terms.iter().enumerate() {
            basis.set_col(j, &predict(t, cols)?);
        }
        let scales = basis.col_norms();
        if scales.iter().any(|s| !s.is_finite() || *s == 0.) {
            return None;
        }
        for row in basis.as_mut_slice().chunks_exact_mut(terms.len()) {
            row.iter_mut().zip(&scales).for_each(|(a, b)| *a /= b);
        }
        let contrasts = directions(&basis.slice_rows(0, n), terms.len()..terms.len() + checks);
        Some(Self { basis, terms, contrasts, scales, affine: d + 1 })
    }

    fn linear(&self, coeff: &[f64]) -> Expr {
        let cutoff = 1e-9 * max_abs(coeff);
        Expr::sum(coeff.iter().enumerate().filter(|(_, c)| c.abs() > cutoff).map(|(i, c)| constant(c / self.scales[i]) * &self.terms[i]))
    }

    fn decode(&self, z: &[f64], cols: &Columns) -> Option<Expr> {
        let n = self.contrasts.cols();
        let peak = max_abs(&z[..n]);
        if !peak.is_finite() || peak == 0. {
            return None;
        }
        let panel = Mat::from_fn(n, self.affine + 1, |i, j| {
            let t = z[i] / peak;
            if j == self.affine { t * t } else { 2. * t * self.basis[(i, j)] }
        });
        let reduced = self.contrasts.matmul(&panel);
        let b = reduced.col(self.affine);
        let a = Mat::from_fn(reduced.rows(), self.affine, |i, j| reduced[(i, j)]);
        let mut offset = lstsq(&a, &b, Some(1e-11)).ok()?.x;
        let defect: Vec<_> = a.matvec(&offset).iter().zip(&b).map(|(p, t)| p - t).collect();
        if norm(&defect) > 1e-10 {
            return None;
        }
        offset.iter_mut().for_each(|v| *v *= peak);
        let trend = self.linear(&offset);
        let delta: Vec<_> = z.iter().zip(predict(&trend, cols)?).map(|(v, t)| v - t).collect();
        let positive = delta.iter().all(|v| *v >= 0.);
        if !positive && delta.iter().any(|v| *v > 0.) {
            return None;
        }
        let square: Vec<_> = delta.iter().map(|v| v * v).collect();
        if !square.iter().all(|v| v.is_finite()) {
            return None;
        }
        let dense = lstsq(&self.basis, &square, Some(1e-11)).ok()?.x;
        let floor = 1e-8 * max_abs(&dense);
        let ids: Vec<_> = (0..dense.len()).filter(|&j| dense[j].abs() > floor).collect();
        if ids.is_empty() || ids.len() > 12 {
            return None;
        }
        let fit = lstsq(&self.basis.select_cols(&ids), &square, Some(1e-11)).ok()?;
        let root = Expr::sum(ids.iter().zip(fit.x).map(|(&j, c)| constant(c / self.scales[j]) * &self.terms[j])).sqrt();
        Some(if positive { trend + root } else { trend - root })
    }
}

fn shifts(x: &Mat, y: &[f64]) -> Vec<(usize, usize)> {
    let d = x.cols();
    let mut ranked = Vec::new();
    for i in 0..=2 * d {
        for j in i..=2 * d {
            if i > 0 && j == i + d {
                continue;
            }
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for (row, &v) in x.row_iter().zip(y) {
                let value = |a: usize| {
                    if a == 0 {
                        0.
                    } else if a <= d {
                        row[a - 1]
                    } else {
                        -row[a - 1 - d]
                    }
                };
                let t = v - value(i) - value(j);
                lo = lo.min(t);
                hi = hi.max(t);
            }
            if lo > -40. && hi < 40. {
                ranked.push((hi - lo, (i, j)));
            }
        }
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    ranked.into_iter().take(8).map(|(_, ids)| ids).collect()
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1e-10..1e10).contains(&max_abs(y)) || x.cols() > 7 {
        return None;
    }
    let cols = Columns::new(x);
    let space = Space::new(x, &cols)?;
    let d = x.cols();
    let shift = |i: usize| {
        if i == 0 {
            Expr::zero()
        } else if i <= d {
            Expr::sym(i - 1)
        } else {
            -Expr::sym(i - 1 - d)
        }
    };
    let mut z = vec![0.; y.len()];
    let mut try_link = |link: &[f64], bypass: Option<&Expr>| {
        for j in 0..=d {
            if j == 0 {
                z.copy_from_slice(link);
            } else {
                for ((v, t), m) in z.iter_mut().zip(link).zip(cols.col(j - 1)) {
                    *v = t / m;
                }
            }
            if !z.iter().all(|v| v.is_finite()) || ptp(&z) == 0. {
                continue;
            }
            let Some(inner) = space.decode(&z, &cols) else { continue };
            let product = if j == 0 { inner } else { Expr::sym(j - 1) * inner };
            let expr = if let Some(b) = bypass { b + &product.log() } else { product };
            if predict(&expr, &cols).and_then(|v| fvu(&v, y)).is_some_and(|e| e < 1e-22) {
                return Some(expr);
            }
        }
        None
    };
    if let Some(expr) = try_link(y, None) {
        return Some(expr);
    }
    for (i, j) in shifts(x, y) {
        let b = shift(i) + shift(j);
        let mut v = cols.eval(&b);
        for (t, u) in v.iter_mut().zip(y) {
            *t = (u - *t).exp();
        }
        if let Some(expr) = try_link(&v, Some(&b)) {
            return Some(expr);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn affine_and_ratio_terms_inside_a_logarithm() {
        let draw = |seed| Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(0.25, 4., 640));
        let x = draw(71);
        let test = Columns::new(&draw(817));
        for law in ["x2-x4+log(x1*(0.6*x0+x4+sqrt(1.7*x0/x3+2*x2+3)))", "x2*(x1-2*x4-sqrt(x2*x0+1.23*x1/x3))"] {
            let truth = parse(law).unwrap();
            let y = Columns::new(&x).eval(&truth);
            let answer = propose(&x, &y).unwrap_or_else(|| panic!("no law: {law}"));
            assert!(fvu(&test.eval(&answer), &test.eval(&truth)).unwrap() < 1e-18, "{answer}");
        }
    }
}
