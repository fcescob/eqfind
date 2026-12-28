use super::*;

pub(super) fn estimate(panel: &Panel, amplitude: f64, phase: Expr, sine: bool, gradient: &[Expr]) -> Option<Expr> {
    let n = panel.y.len();
    let k = gradient.len();
    let mut jac = Mat::zeros(n, k + 1);
    for (j, e) in gradient.iter().enumerate() {
        jac.set_col(j, &predict(e, &panel.cols)?);
    }
    let angles = predict(&phase, &panel.cols)?;
    let mut residual = Vec::with_capacity(n);
    for (i, &t) in angles.iter().enumerate() {
        let (s, c) = t.sin_cos();
        let (value, slope) = if sine { (s, c) } else { (c, -s) };
        let error = (panel.y[i] - amplitude * value).abs();
        residual.push(error);
        let weight = 1. / (1. + (error / (0.17 * panel.peak)).powi(2));
        for a in &mut jac.row_mut(i)[..k] {
            *a *= weight * slope * amplitude;
        }
        jac[(i, k)] = weight * value;
    }
    let wave = Expr::float(amplitude) * if sine { phase.sin() } else { phase.cos() };
    let sigma = median(&residual) / 0.6744897501960817;
    if !(sigma < 0.15 * panel.peak) {
        return None;
    }
    if sigma <= 1e-12 * panel.peak {
        return Some(wave);
    }
    let scales = jac.col_norms();
    if scales.iter().any(|t| !t.is_normal()) {
        return None;
    }
    for row in jac.as_mut_slice().chunks_exact_mut(k + 1) {
        for (v, s) in row.iter_mut().zip(&scales) {
            *v /= s;
        }
    }
    let (_, r) = eqfind_core::linalg::qr(&jac);
    let mut terms = Vec::new();
    let mut column = vec![0.; k + 1];
    for j in 0..=k {
        if !(r[(j, j)].abs() > 1e-10) {
            return None;
        }
        for i in (0..=j).rev() {
            let rhs = if i == j { 1. } else { -dot(&r.row(i)[i + 1..=j], &column[i + 1..=j]) };
            column[i] = rhs / r[(i, i)];
        }
        let component = Expr::sum(gradient.iter().take(j + 1).enumerate().map(|(i, e)| Expr::float(sigma * column[i] / scales[i]) * e));
        terms.push(component.powi(2));
    }
    let decay = (-Expr::half() * Expr::sum(terms)).exp();
    Some(wave * decay)
}
