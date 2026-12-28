use super::super::{ptp, spectrum::strongest};
use super::{Data, Expr, PI, all_finite, fit, median};

fn rate(t: &[f64], residual: &[f64], gain: f64) -> Option<(f64, f64)> {
    let span = ptp(t);
    if !span.is_normal() || !gain.is_normal() {
        return None;
    }
    let samples = t.iter().zip(residual).map(|(&u, &v)| {
        let z = v / gain;
        let w = 2. / (1. + z * z);
        (u, w - 1., w * z)
    });
    let peak = strongest::<192>(PI / span, 1, samples)?;
    (peak.strength > 0.67).then_some((peak.rate * 0.5, peak.phase * 0.5))
}

fn clear_polynomial(data: &Data<'_>, i: usize, j: usize, z: &[f64], p: i32) -> Option<Expr> {
    let x = data.x;
    let u = x.col(i);
    let basis: Vec<_> = u.iter().map(|t| t.powi(p)).collect();
    let mut residual: Vec<_> = z.iter().zip(&basis).map(|(r, v)| r / v).collect();
    if !all_finite(&residual) {
        return None;
    }
    let mut a = median(&residual);
    if residual.iter().filter(|&&r| (r - a).abs() <= 0.25 * a.abs()).count() * 2 < z.len() {
        return None;
    }
    let mut c = 0.;
    let mut amp = 0.;
    for _ in 0..6 {
        for ((r, &v), &b) in residual.iter_mut().zip(z).zip(&basis) {
            *r = v - a * b - c;
        }
        amp = median(&residual.iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !amp.is_normal() {
            return None;
        }
        let (mut h, mut s, mut q, mut e, mut f) = (0., 0., 0., 0., 0.);
        for (&b, &r) in basis.iter().zip(&residual) {
            let w = 1. / (amp * amp + r * r);
            h += w;
            s += w * b;
            q += w * b * b;
            e += w * r;
            f += w * r * b;
        }
        let det = q * h - s * s;
        if !det.is_normal() {
            return None;
        }
        a += (h * f - s * e) / det;
        c += (q * e - s * f) / det;
    }
    for axis in 0..x.cols() {
        let t = x.col(axis);
        let Some((k, d)) = rate(&t, &residual, amp) else { continue };
        let Some([a, c, g, k, d]) = fit(z.len(), 10, [a, c, amp, k, d], |l, [a, c, g, k, d]| {
            let r = z[l] - a * basis[l] - c;
            let (s, co) = (k * t[l] + d).sin_cos();
            let w = r.hypot(g).recip();
            let h = w * (r * s + g * co);
            (w * (r * co - g * s), [w * basis[l] * co, w * co, w * s, h * t[l], h])
        }) else {
            continue;
        };
        if let Some(law) = data.finish(|num| {
            let phase = num(k) * Expr::sym(axis) + if d.abs() < 1e-13 { Expr::zero() } else { num(d) };
            let trend = num(a) * Expr::sym(i).powi(i64::from(p)) + if c.abs() < 1e-13 * g.abs() { Expr::zero() } else { num(c) };
            Expr::sym(i) / (Expr::sym(j) * (trend + num(g) * phase.tan()))
        }) {
            return Some(law);
        }
    }
    None
}

fn competing(data: &Data<'_>, i: usize, j: usize, sign: f64, order: &[usize]) -> Option<Expr> {
    let (x, y) = (data.x, data.y);
    let n = y.len();
    let t = |l: usize| sign * x[(l, i)];
    let end = &order[n - n / 20..];
    let tail: Vec<_> = end.iter().map(|&l| y[l]).collect();
    let c = median(&tail);
    let width = ptp(&tail);
    if width > 1e-4 * data.size {
        return None;
    }
    let mut samples = Vec::new();
    for &l in &order[n / 2..] {
        let h = y[l] - c;
        if h.abs() > (100. * width).max(1e-10 * data.size) && h.abs() < 0.03 * data.size {
            samples.push((t(l), x[(l, j)] / h));
        }
    }
    if samples.len() < 10 {
        return None;
    }
    let count = samples.len() as f64;
    let center = samples.iter().map(|p| p.0).sum::<f64>() / count;
    let mean = samples.iter().map(|p| p.1.abs().ln()).sum::<f64>() / count;
    let k = samples.iter().map(|&(u, v)| (u - center) * (v.abs().ln() - mean)).sum::<f64>() / samples.iter().map(|p| (p.0 - center).powi(2)).sum::<f64>();
    if k <= 0. || !k.is_normal() || samples.iter().filter(|p| (p.1.abs().ln() - mean - k * (p.0 - center)).abs() < 0.05).count() * 2 < samples.len() {
        return None;
    }
    let b = (mean - k * center).exp().copysign(samples.last()?.1);
    let rows = &order[..n * 2 / 5];
    let u: Vec<_> = rows.iter().map(|&l| t(l)).collect();
    let z: Vec<_> = rows.iter().map(|&l| x[(l, j)] / (y[l] - c) - b * (k * t(l)).exp()).collect();
    if !all_finite(&z) {
        return None;
    }
    let g = median(&z.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let (r, d) = rate(&u, &z, g)?;
    let [c, k, b, g, r, d] = fit(n, 12, [c, k, b, g, r, d], |l, [c, k, b, g, r, d]| {
        let (u, v) = (t(l), x[(l, j)]);
        let (s, co) = (r * u + d).sin_cos();
        let delta = y[l] - c;
        let e = (k * u).exp();
        let den = b * e * co + g * s;
        let w = (v.abs() + den.abs() + delta.abs() * ((b * e).abs() + g.abs())).recip();
        let h = w * (delta * (g * co - b * e * s) + v * s);
        let a = w * delta * co * e;
        (w * (v * co - delta * den), [-w * den, a * b * u, a, w * delta * s, h * u, h])
    })?;
    data.finish(|num| {
        let u = Expr::sym(i);
        let phase = num(r * sign) * &u + if d.abs() < 1e-13 { Expr::zero() } else { num(d) };
        num(c) + Expr::sym(j) / (num(b) * (num(k * sign) * u).exp() + num(g) * phase.tan())
    })
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let (x, y) = (data.x, data.y);
    let (n, d) = x.shape();
    if !(2..=4).contains(&d) || !y.iter().any(|z| z.abs() > 5. * data.size) {
        return None;
    }
    let mut order: Vec<_> = (0..n).collect();
    for i in 0..d {
        order.sort_unstable_by(|&a, &b| x[(a, i)].total_cmp(&x[(b, i)]));
        for sign in [1., -1.] {
            for j in 0..d {
                if j != i
                    && let Some(law) = competing(data, i, j, sign, &order)
                {
                    return Some(law);
                }
            }
            order.reverse();
        }
    }
    if !y.contains(&0.) {
        for i in 0..d {
            for j in 0..d {
                if i == j {
                    continue;
                }
                let z: Vec<_> = x.row_iter().zip(y).map(|(r, &v)| r[i] / (r[j] * v)).collect();
                for p in 1..=3 {
                    if let Some(law) = clear_polynomial(data, i, j, &z, p) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}
