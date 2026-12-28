use crate::tensor::power_gram;
use eqfind_core::linalg::{all_finite, dot, eigh, max_abs, mean, norm, std};
use eqfind_core::{Expr, Mat, Node};

struct Ridge {
    degree: i32,
    weights: Vec<f64>,
    intercept: f64,
    press: f64,
}

fn choose(z: &Mat, y: &[f64]) -> Option<Ridge> {
    let n = z.rows();
    let mut best: Option<Ridge> = None;
    for degree in 2..=4 {
        let k = power_gram(z, degree)?;
        let (s, u) = eigh(&k).ok()?;
        let scale = s[n - 1];
        if !(scale > 0. && scale.is_finite()) {
            continue;
        }
        let uy = u.tmatvec(y);
        let ones = u.tmatvec(&vec![1.; n]);
        let squares = Mat::from_fn(n, n, |i, j| u[(i, j)].powi(2));
        for ridge in [1e-8, 1e-6, 1e-4, 1e-2, 1.] {
            let inv: Vec<_> = s.iter().map(|v| 1. / (v.max(0.) + scale * ridge)).collect();
            let c: Vec<_> = ones.iter().zip(&inv).map(|(x, w)| x * w).collect();
            let total = dot(&c, &ones);
            let intercept = dot(&c, &uy) / total;
            let coeff: Vec<_> = uy.iter().zip(&ones).zip(&inv).map(|((v, w), d)| (v - intercept * w) * d).collect();
            let weights = u.matvec(&coeff);
            let off = u.matvec(&c);
            let diag = squares.matvec(&inv);
            let mut press = 0.;
            for i in 0..n {
                let size = diag[i] - off[i].powi(2) / total;
                if !(size > 1e-10 * diag[i]) {
                    press = f64::INFINITY;
                    break;
                }
                press += (weights[i] / size).powi(2);
            }
            if press.is_finite() && best.as_ref().is_none_or(|old| press < old.press) {
                best = Some(Ridge { degree, weights, intercept, press });
            }
        }
    }
    best
}

fn horner(z: &Mat, weights: &[f64], features: &[Expr], col: usize, degree: usize) -> Expr {
    if col == features.len() || degree == 0 {
        let (mut value, mut lost) = (0.0_f64, 0.);
        for &w in weights {
            let sum = value + w;
            lost += if value.abs() >= w.abs() { (value - sum) + w } else { (w - sum) + value };
            value = sum;
        }
        return Expr::float(value + lost);
    }
    let mut terms = Vec::with_capacity(degree + 1);
    let mut next = [0.; 128];
    next[..weights.len()].copy_from_slice(weights);
    for j in 0..=degree {
        if j > 0 {
            let ratio = (degree + 1 - j) as f64 / j as f64;
            for (w, x) in next.iter_mut().zip(z.col_iter(col)) {
                *w *= ratio * x;
            }
        }
        terms.push(horner(z, &next[..weights.len()], features, col + 1, degree - j));
    }
    let mut value = terms.pop().unwrap();
    while let Some(c) = terms.pop() {
        let product = Expr::raw(Node::Mul([features[col].clone(), value].into()));
        value = Expr::raw(Node::Add([c, product].into()));
    }
    value
}

pub(super) fn fit(x: &Mat, y: &[f64]) -> Option<(Expr, f64)> {
    let (n, d) = x.shape();
    if n > 128 || d > 8 {
        return None;
    }
    let unit = max_abs(y);
    if unit == 0. {
        return None;
    }
    let mut z = Mat::filled(n, d + 1, 1.);
    let mut features = Vec::new();
    for (j, symbol) in Expr::inputs(d).into_iter().enumerate() {
        let col = x.col(j);
        let m = mean(&col);
        let scale = std(&col) * (d as f64).sqrt();
        if !(scale > 0. && scale.is_finite()) {
            return None;
        }
        for i in 0..n {
            z[(i, j)] = (col[i] - m) / scale;
        }
        features.push((symbol - Expr::float(m)) / Expr::float(scale));
    }
    let scaled: Vec<_> = y.iter().map(|v| v / unit).collect();
    let Ridge { degree, weights, intercept, press } = choose(&z, &scaled)?;
    if !all_finite(&weights) {
        return None;
    }
    let terms = (1..=degree as usize).fold(1, |p, k| p * (d + k) / k);
    let readout = if terms < n * (d + 1) {
        horner(&z, &weights, &features, 0, degree as usize)
    } else {
        Expr::sum(weights.into_iter().enumerate().map(|(i, w)| {
            let coordinate = Expr::sum(features.iter().enumerate().map(|(j, s)| s.clone() * Expr::float(z[(i, j)]))) + Expr::one();
            Expr::float(w) * coordinate.powi(i64::from(degree))
        }))
    };
    let expr = Expr::float(unit) * (Expr::float(intercept) + readout);
    let rmse = unit * (press / n as f64).sqrt();
    if expr.has_special() || !rmse.is_finite() {
        return None;
    }
    let pred = eqfind_core::values(&expr, x);
    let residual: Vec<_> = pred.iter().zip(y).map(|(p, y)| (p - y) / unit).collect();
    (norm(&residual) <= press.sqrt() + 1e-8).then_some((expr, rmse))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_external_error_instead_of_accepting_an_interpolant() {
        let x = Mat::from_fn(27, 2, |i, j| ((i * (2 + j * 9) + j) % 29) as f64 / 13. - 1.);
        let law = |r: &[f64]| 0.5 + r[0] * r[1] + r[0] * r[0];
        let y = x.row_iter().map(law).collect::<Vec<_>>();
        let (e, error) = fit(&x, &y).unwrap();
        let r = [0.35, -0.75];
        assert!(error < 1e-5 && (e.eval_at(&r) - law(&r)).abs() < 1e-5);
    }
}
