use eqfind_core::linalg::{norm, qr, std};
use eqfind_core::{Columns, Expr, Mat, Program};

pub(super) fn cost(e: &Expr, cols: &Columns, y: &[f64]) -> Option<f64> {
    let (program, mut params) = Program::parametric(e);
    let n = y.len();
    let p = params.len();
    let inputs: Vec<_> = (0..cols.dimension()).map(|i| cols.col(i)).collect();
    let mut residual = program.run(&inputs, n, &params);
    for (r, t) in residual.iter_mut().zip(y) {
        *r -= t;
    }
    let scale = std(y);
    let noise = norm(&residual) / (n as f64).sqrt();
    if !(noise.is_finite() && scale.is_normal()) {
        return None;
    }
    let s = noise.max(1e-12 * scale);
    let mut price = (s / scale).ln() * n as f64 + std::f64::consts::LN_2 * (e.count_ops() as f64);
    if p > 0 {
        let h = f64::EPSILON.cbrt();
        let mut a = Mat::zeros(n + p, p);
        for k in 0..p {
            a[(n + k, k)] = 1.;
            let v = params[k];
            if v == 0. {
                continue;
            }
            params[k] = v * (1. + h);
            let plus = program.run(&inputs, n, &params);
            params[k] = v * (1. - h);
            let minus = program.run(&inputs, n, &params);
            params[k] = v;
            for i in 0..n {
                a[(i, k)] = (plus[i] - minus[i]) / (2. * h * s);
            }
        }
        if !a.is_finite() {
            return None;
        }
        let (_, r) = qr(&a);
        for i in 0..p {
            price += r[(i, i)].abs().ln();
        }
    }
    price.is_finite().then_some(price)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn redundant_coefficients_do_not_hide_extreme_cancellation() {
        let x = Mat::from_fn(60, 2, |i, _| i as f64 - 23.);
        let y: Vec<_> = x.col_iter(0).enumerate().map(|(i, t)| 1.5 * t + 0.01 * (2.5 * i as f64).sin()).collect();
        let cols = Columns::new(&x);
        let stable = parse("1.9*x0 - 0.4*x1").unwrap();
        let fragile = parse("1000000.5*x0 - 999999.0*x1").unwrap();
        assert!(cost(&fragile, &cols, &y).unwrap() > cost(&stable, &cols, &y).unwrap() + 10.);
    }
}
