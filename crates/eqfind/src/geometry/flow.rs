use std::f64::consts::PI;

use eqfind_core::Expr;

use super::rational;

fn cross(y: [f64; 4]) -> Option<f64> {
    let [a, b, c, d] = [y[1] - y[0], y[3] - y[2], y[2] - y[0], y[3] - y[1]];
    if (a.is_sign_negative() ^ b.is_sign_negative()) != (c.is_sign_negative() ^ d.is_sign_negative()) {
        return None;
    }
    let value = (a.abs().ln() - c.abs().ln()) + (b.abs().ln() - d.abs().ln());
    (value.is_finite() && value < 0.).then_some(value)
}

fn invert(t: [f64; 4], y: [f64; 4]) -> Option<f64> {
    let observed = cross(y)?;
    let span = t[3] - t[0];
    let [a, b, c] = std::array::from_fn(|i| (t[i + 1] - t[i]) / span);
    if !(a > 0. && b > 0. && c > 0.) {
        return None;
    }
    let linear = (a / (a + b)).ln() + (c / (c + b)).ln();
    if (linear - observed).abs() < 1e-13 {
        return None;
    }
    let (mut lo, mut hi) = if observed < linear { (0., -observed / (2. * b)) } else { (-PI, 0.) };
    for _ in 0..55 {
        let w = 0.5 * (lo + hi);
        let part = |gap: f64| {
            let s = |x: f64| if w > 0. { -(-2. * w * x).exp_m1() } else { (-w * x).sin() };
            (s(gap) / s(gap + b)).ln()
        };
        let predicted = part(a) + part(c) - 2. * w.max(0.) * b;
        if predicted > observed {
            lo = w;
        } else {
            hi = w;
        }
    }
    let rate = (lo + hi) * 0.5 / span;
    rate.is_normal().then_some(rate)
}

pub(super) fn estimate(t: &[f64], y: &[f64], order: &[usize]) -> Option<f64> {
    let end = order.len() - 1;
    let mut rates = [0.; 7];
    let mut count = 0;
    for (a, b) in [(0, 8), (0, 7), (1, 8), (1, 7), (2, 6), (0, 4), (4, 8)] {
        let ids = std::array::from_fn(|j| order[(3 * a + j * (b - a)) * end / 24]);
        if let Some(rate) = invert(ids.map(|i| t[i]), ids.map(|i| y[i])) {
            rates[count] = rate;
            count += 1;
        }
    }
    if count < 2 {
        return None;
    }
    let rates = &mut rates[..count];
    rates.sort_unstable_by(f64::total_cmp);
    let w = rates[count / 2];
    (w > 0. || -w * (t[order[end]] - t[order[0]]) < PI).then_some(w)
}

pub(super) fn chart(t: &[f64], x: &Expr, center: f64, rate: f64) -> (Vec<f64>, Expr) {
    let angle = Expr::float(rate.abs()) * (x - Expr::float(center));
    let transform = if rate > 0. { f64::tanh } else { f64::tan };
    let u = t.iter().map(|&v| transform(rate.abs() * (v - center))).collect();
    (u, if rate > 0. { angle.tanh() } else { angle.tan() })
}

fn sparse(t: &[f64], y: &[f64], x: &Expr, mut k: f64, reciprocal: bool) -> Option<Expr> {
    let power = if reciprocal { -1. } else { 1. };
    let sign = t[0].signum() * k.signum() * y[0].signum();
    for iteration in 0..8 {
        let (mut mean, mut slope, mut cov, mut var) = (0., 0., 0., 0.);
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, (&a, &b)) in t.iter().zip(y).enumerate() {
            let z = k * a;
            if z == 0. || b == 0. || z.signum() * b.signum() != sign {
                return None;
            }
            let log = if z > 40. { z } else { z.exp_m1().abs().ln() };
            let value = b.abs().ln() - power * log;
            let derivative = power * z / -(-z).exp_m1();
            range = (range.0.min(value), range.1.max(value));
            let n = (i + 1) as f64;
            let diff = derivative - slope;
            slope += diff / n;
            mean += (value - mean) / n;
            cov += diff * (value - mean);
            var += diff * (derivative - slope);
        }
        if range.1 - range.0 < 5e-10 && (iteration == 7 || range.1 - range.0 < 1e-13 || cov.abs() <= 1e-12 * var) {
            let gain = mean.exp().copysign(sign);
            if !gain.is_normal() {
                return None;
            }
            let z = Expr::float(k) * x;
            let term = if t.iter().any(|a| (k * a).abs() < 1e-4) {
                let half = z * Expr::half();
                Expr::int(2) * half.exp() * half.sinh()
            } else {
                z.exp() - 1
            };
            return Some(Expr::float(gain) * if reciprocal { term.recip() } else { term });
        }
        if !(var > 0.) || !cov.is_finite() {
            return None;
        }
        k *= (cov / var).clamp(-1., 1.).exp();
    }
    None
}

pub(super) fn ordered(mut values: impl Iterator<Item = f64>) -> bool {
    let mut last = f64::NAN;
    let (mut rises, mut falls) = (0, 0);
    values.all(|v| {
        rises += usize::from(v > last);
        falls += usize::from(v < last);
        last = v;
        v.is_finite() && rises.min(falls) <= 1
    })
}

pub(super) fn recover(t: &[f64], y: &[f64], x: &Expr, order: &[usize]) -> Option<(usize, Expr)> {
    let rate = estimate(t, y, order)?;
    if rate > 0. {
        for k in [2. * rate, -2. * rate] {
            for inverse in [false, true] {
                if let Some(law) = sparse(t, y, x, k, inverse) {
                    return Some((1, law));
                }
            }
        }
    }
    let mid = 0.5 * t[order[0]] + 0.5 * t[*order.last()?];
    let (u, v) = chart(t, x, mid, rate);
    rational(&u, y, &v, 1).map(|law| (3, law))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn irregular_cross_ratio_recovers_both_branches_through_inversion() {
        let t = [-1.4_f64, -0.5, 0.13, 1.2];
        for w in [0.7_f64, -0.35] {
            let y = t.map(|a| {
                let z = if w > 0. { (w * a).tanh() } else { (-w * a).tan() };
                (1.3 + z) / (1.7 - 0.1 * z)
            });
            for v in [y, y.map(f64::recip)] {
                assert!((invert(t, v).unwrap() - w).abs() < 1e-12);
            }
        }
        assert!(invert(t, [1.; 4]).is_none());
        assert!(invert(t, t).is_none());
    }
}
