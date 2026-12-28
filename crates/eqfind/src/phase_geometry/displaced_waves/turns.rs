use super::super::fit;
use super::{Columns, Curve, Expr, Mat, PI, dot, evaluate, fvu, max_abs, norm, solve, spectrum};

fn prediction(data: &Curve, law: Expr) -> Option<Expr> {
    let p = evaluate(&law, &Columns::new(&data.x))?;
    (fvu(&p, &data.y)? <= 1e-14 && p.iter().zip(&data.y).all(|(p, t)| (p - t).abs() <= 1e-6 * (t.abs() + data.scale))).then_some(law)
}

fn powered(data: &Curve) -> Option<Expr> {
    let x = data.t();
    let y = &data.y;
    let basis = |t: f64| [1., t, t * t];
    let peak = max_abs(y);
    for gain in [1., peak] {
        if peak > gain {
            continue;
        }
        for k in [3, 5, 7] {
            let z: Vec<_> = y.iter().map(|&v| (v / gain).asin().abs().powf(1. / f64::from(k)).copysign(v)).collect();
            const WIDTH: usize = 24;
            for i in (0..=x.len() - WIDTH).step_by(WIDTH / 2) {
                let mut a = Mat::from_fn(WIDTH, 3, |r, j| basis(x[i + r])[j]);
                let Some(p) = solve(&mut a, &z[i..i + WIDTH]) else { continue };
                let tol = if gain == 1. { 1e-10 } else { 1e-4 };
                if (i..i + WIDTH).any(|j| (dot(&basis(x[j]), &p) - z[j]).abs() > tol) {
                    continue;
                }
                let mut seed = [p[0], p[1], p[2], gain];
                if gain != 1. {
                    let Some(q) = fit(WIDTH, 5, seed, |j, q| power_row(x[i + j], y[i + j], k, q)) else { continue };
                    seed = q;
                }
                if let Some(law) = refine_power(data, seed, k) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn power_row(t: f64, y: f64, k: i32, [a, b, c, gain]: [f64; 4]) -> (f64, [f64; 4]) {
    let q = a + t * (b + c * t);
    let (s, cos) = q.powi(k).sin_cos();
    let d = gain * cos * f64::from(k) * q.powi(k - 1);
    (y - gain * s, [d, d * t, d * t * t, s])
}

fn refine_power(data: &Curve, seed: [f64; 4], k: i32) -> Option<Expr> {
    let x = data.t();
    if x.iter().zip(&data.y).any(|(&t, &y)| power_row(t, y, k, seed).0.abs() > 0.5 * seed[3]) {
        return None;
    }
    let [a, b, c, gain] = fit(x.len(), 3, seed, |i, p| power_row(x[i], data.y[i], k, p))?;
    let axis = Expr::sym(0);
    let curve = |b, c| &axis * (Expr::float(b) + Expr::float(c) * &axis);
    if a.abs() < 1e-12 && (gain - 1.).abs() < 1e-8 {
        let sparse = fit(x.len(), 1, [b, c], |i, [b, c]| {
            let t = x[i];
            let u = b + c * t;
            let (s, cos) = (t.powi(k) * u.powi(k)).sin_cos();
            let d = f64::from(k) * cos * t.powi(k) * u.powi(k - 1);
            (data.y[i] - s, [d, d * t])
        });
        if let Some([b, c]) = sparse
            && let Some(law) = prediction(data, curve(b, c).powi(i64::from(k)).sin())
        {
            return Some(law);
        }
    }
    prediction(data, Expr::float(gain) * (Expr::float(a) + curve(b, c)).powi(i64::from(k)).sin())
}

fn ridge(data: &Curve) -> Option<Expr> {
    const CORE: usize = 48;
    let mut ids: Vec<_> = (0..data.y.len()).collect();
    ids.sort_unstable_by(|&i, &j| data.t()[i].abs().total_cmp(&data.t()[j].abs()));
    let t = |i: usize| data.t()[ids[i]];
    if t(0) == 0. {
        return None;
    }
    let y: Vec<_> = ids.iter().map(|&i| data.y[i]).collect();
    let mut poly = Mat::from_fn(CORE, 3, |i, j| [1., t(i), t(i) * t(i)][j]);
    let p = solve(&mut poly, &y[..CORE])?;
    let mut r = [0.; CORE];
    for (i, v) in r.iter_mut().enumerate() {
        *v = (y[i] - p[0]) / t(i) - p[1] - p[2] * t(i);
    }
    let size = norm(&r) / (CORE as f64).sqrt();
    if !size.is_normal() {
        return None;
    }
    let step = PI / (t(CORE - 1).powi(2) - t(0).powi(2));
    let points = r.iter().enumerate().map(|(i, v)| (t(i) * t(i), (v / size).clamp(-2., 2.)));
    let peak = spectrum::strongest_real::<8192>(step, 1, points)?;
    if peak.strength < 0.43 {
        return None;
    }
    let (mut a, mut b) = (peak.rate, 0.);
    let mut n = CORE;
    loop {
        let mut h = Mat::zeros(n, 7);
        let mut jac = Mat::zeros(n, 9);
        let mut rhs = vec![0.; n];
        let tolerance = 1e-9 * norm(&y[..n]);
        for iter in 0..12 {
            for i in 0..n {
                let x = t(i);
                let (s, c) = (x * (a * x + b)).sin_cos();
                h.row_mut(i).copy_from_slice(&[1., x, x * x, s, c, x * s, x * c]);
                jac.row_mut(i)[..7].copy_from_slice(h.row(i));
            }
            let p = solve(&mut h, &y[..n])?;
            for i in 0..n {
                let x = t(i);
                let row = jac.row_mut(i);
                rhs[i] = y[i] - dot(&row[..7], &p);
                let d = row[4] * (p[3] + x * p[5]) - row[3] * (p[4] + x * p[6]);
                row[7] = x * x * d;
                row[8] = x * d;
            }
            if norm(&rhs) <= tolerance {
                if n == y.len() {
                    let x = Expr::sym(0);
                    let f = Expr::float;
                    let phase = &x * (f(a) * &x + f(b));
                    let trend = f(p[0]) + f(p[1]) * &x + f(p[2]) * x.powi(2);
                    return prediction(data, trend + (f(p[3]) + f(p[5]) * &x) * phase.sin() + (f(p[4]) + f(p[6]) * &x) * phase.cos());
                }
                break;
            }
            if iter == 11 {
                return None;
            }
            let delta = solve(&mut jac, &rhs)?;
            a += delta[7];
            b += delta[8];
        }
        n = (n * 2).min(y.len());
    }
}

pub(super) fn identify(data: &Curve) -> Option<Expr> {
    if data.reversals < data.y.len() / 4 {
        return None;
    }
    if data.t()[0] < 0.
        && data.t()[data.y.len() - 1] > 0.
        && let Some(law) = ridge(data)
    {
        return Some(law);
    }
    powered(data)
}
