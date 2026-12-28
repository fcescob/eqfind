use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, lstsq, max_abs, norm, ptp, qr};
use eqfind_core::{Columns, Expr, Mat};

fn reject(v: &mut [f64], q: &Mat) {
    for row in q.row_iter() {
        axpy(-dot(v, row), row, v);
    }
}

fn rate(y: &[f64], t: &[f64], q: &Mat, initial: f64) -> Option<f64> {
    let mut a = initial;
    let mut v = vec![0.; y.len()];
    let mut derivative = vec![0.; y.len()];
    let mut previous = f64::INFINITY;
    for _ in 0..15 {
        let mut peak = f64::NEG_INFINITY;
        for i in 0..y.len() {
            v[i] = y[i] - a * t[i];
            peak = peak.max(v[i]);
        }
        if peak.abs() > 300. {
            return None;
        }
        for s in &mut v {
            *s = (*s - peak).exp();
        }
        let size = norm(&v);
        for s in &mut v {
            *s /= size;
        }
        let center = v.iter().zip(t).map(|(u, x)| u * u * x).sum::<f64>();
        for i in 0..y.len() {
            derivative[i] = (center - t[i]) * v[i];
        }
        reject(&mut v, q);
        let loss = dot(&v, &v);
        if loss < 1e-26 {
            return Some(a);
        }
        if !loss.is_finite() || loss >= previous || loss > 0.85 {
            break;
        }
        previous = loss;
        reject(&mut derivative, q);
        let slope = dot(&derivative, &derivative);
        if slope <= 1e-24 {
            break;
        }
        a -= dot(&v, &derivative) / slope;
    }
    None
}

fn fit(x: &Mat, cols: &Columns, y: &[f64], root: Expr) -> Option<Expr> {
    let r = predict(&root, cols)?;
    let d = x.cols();
    let basis = Mat::from_fn(y.len(), d + 2, |i, j| match j {
        0 => 1.,
        1 => r[i],
        _ => x[(i, j - 2)],
    });
    let linear = lstsq(&basis, y, Some(1e-12)).ok()?;
    if linear.rank < d + 2 {
        return None;
    }
    let scales = basis.col_norms();
    let read = |weights: &[f64]| {
        let cutoff = 1e-10 * norm(&basis.matvec(weights));
        if weights[1].abs() * scales[1] <= cutoff {
            return None;
        }
        Some(Expr::sum(weights.iter().enumerate().filter(|(i, c)| c.abs() * scales[*i] > cutoff).map(|(j, &c)| {
            let t = match j {
                0 => Expr::one(),
                1 => root.clone(),
                _ => Expr::sym(j - 2),
            };
            constant(c) * t
        })))
    };
    let verified = |expr: &Expr| predict(expr, cols).and_then(|v| fvu(&v, y)).is_some_and(|e| e < 1e-22);
    if let Some(model) = read(&linear.x)
        && verified(&model)
    {
        return Some(model);
    }
    let q = qr(&basis).0.t();
    let mut axes: Vec<_> = (0..d).collect();
    let strength = |j: usize| linear.x[j + 2].abs() * ptp(cols.col(j));
    axes.sort_by(|&a, &b| strength(b).total_cmp(&strength(a)));
    for j in axes.into_iter().take(3) {
        let t = cols.col(j);
        let slope = linear.x[j + 2];
        for initial in [slope, 0., slope.round()] {
            let Some(a) = rate(y, t, &q, initial) else { continue };
            let response: Vec<_> = y.iter().zip(t).map(|(v, s)| (v - a * s).exp()).collect();
            let fit = lstsq(&basis, &response, Some(1e-12)).ok()?;
            if let Some(inner) = read(&fit.x) {
                let model = constant(a) * Expr::sym(j) + inner.log();
                if verified(&model) {
                    return Some(model);
                }
            }
        }
    }
    None
}

fn signature(v: &[f64]) -> Option<u128> {
    let mut bits = 0u128;
    for (i, &z) in v.iter().enumerate() {
        if z == 0. || !z.is_finite() {
            return None;
        }
        bits |= u128::from(z < 0.) << i;
    }
    Some(bits)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(64..=128).contains(&n) || max_abs(y) > 100. {
        return None;
    }
    let cols = Columns::new(x);
    let all = u128::MAX >> (128 - n);
    let mut pairs = Vec::new();
    for i in 0..d {
        let Some(left) = signature(cols.col(i)) else { continue };
        for j in 0..i {
            let Some(right) = signature(cols.col(j)) else { continue };
            let mask = left ^ right;
            if mask.count_ones() >= 4 && (all ^ mask).count_ones() >= 4 {
                pairs.push((mask, i, j));
            }
        }
    }
    if pairs.is_empty() {
        return None;
    }
    let mut log = vec![0.; n];
    let mut combined = vec![0.; n];
    let mut attempts = 0;
    let s = Expr::sym;
    for i in 0..d {
        for j in 0..d {
            for k in [-1i64, 1] {
                if i == j || (k == 1 && i < j) {
                    continue;
                }
                for offset in [0i64, 1, -1] {
                    if !(0..n).all(|r| {
                        let v = x[(r, i)] + k as f64 * x[(r, j)] + offset as f64;
                        if v <= 0. {
                            return false;
                        }
                        log[r] = v.ln();
                        true
                    }) {
                        continue;
                    }
                    for h in 0..d {
                        for sign in [1i64, -1] {
                            for r in 0..n {
                                combined[r] = x[(r, h)] + sign as f64 * log[r];
                            }
                            let Some(bits) = signature(&combined) else { continue };
                            for &(mask, l, m) in &pairs {
                                if mask != bits && mask != all ^ bits {
                                    continue;
                                }
                                let link = (s(i) + k * &s(j) + offset).log();
                                let inner = s(h) + sign * &link;
                                let factor = if mask == bits { inner } else { -inner };
                                for carrier in [s(l) / s(m), s(m) / s(l), s(l) * s(m)] {
                                    if let Some(model) = fit(x, &cols, y, (&factor * carrier).sqrt()) {
                                        return Some(model);
                                    }
                                }
                                attempts += 1;
                                if attempts == 12 {
                                    return None;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn sample(seed: u64, law: &Expr) -> (Mat, Vec<f64>) {
        let mut rng = Generator::new(seed);
        let mut data = Vec::new();
        let mut y = Vec::new();
        while y.len() < 128 {
            let row = rng.uniform_vec(-3., 3., 5);
            let t = law.eval_at(&row);
            if t.is_finite() {
                data.extend(row);
                y.push(t);
            }
        }
        (Mat::from_vec(128, 5, data), y)
    }

    #[test]
    fn signs_identify_shared_factors_and_a_free_log_trend() {
        let law = parse("1.2719*x1+log(6-0.8*x3+0.74*sqrt(x0*(x2-log(x2+x1+1))/x4))").unwrap();
        let (x, mut y) = sample(919, &law);
        let (test, t) = sample(1128, &law);
        let model = propose(&x, &y).unwrap();
        assert!(fvu(&Columns::new(&test).eval(&model), &t).unwrap() < 1e-18);
        y[70] += 0.01;
        assert!(propose(&x, &y).is_none());
    }
}
