use super::{Curve, Expr, Mat, PI, all_finite, constant, dot, max_abs, median, solve, wrap};
use std::f64::consts::FRAC_PI_2;

fn unwrap(z: &mut [f64]) {
    for i in 1..z.len() {
        z[i] = z[i - 1] + wrap(z[i] - z[i - 1]);
    }
}

fn representative(t: f64) -> f64 {
    let t = wrap(t);
    let mut m = 1.;
    for _ in 0..=6 {
        for k in -4..=4 {
            let v = t + f64::from(k) * PI;
            if ((v * m).round() / m - v).abs() < 1e-10 {
                return v;
            }
        }
        m *= 10.;
    }
    t
}

fn projective(data: &Curve, x: &[f64], u: &[f64], squared: bool) -> Option<Expr> {
    let mut h = Mat::from_fn(x.len(), 3, |i, j| [1., x[i], -u[i]][j]);
    let rhs: Vec<_> = x.iter().zip(u).map(|(x, u)| x * u).collect();
    let p = solve(&mut h, &rhs)?;
    if x.iter().zip(u).any(|(&t, &v)| ((p[0] + p[1] * t) / (p[2] + t) - v).abs() > 1e-11) {
        return None;
    }
    for (&t, &y) in data.t().iter().zip(&data.y).step_by(7) {
        let z = ((p[0] + t * p[1]) / (t + p[2])).tan();
        let value = if squared { z * z } else { z };
        if (value - y).abs() > 1e-4 * (1. + y.abs()) {
            return None;
        }
    }
    data.replay(|number| {
        let x = Expr::sym(0);
        let z = ((number(p[0]) + number(p[1]) * &x) / (x + number(p[2]))).tan();
        if squared { z.powi(2) } else { z }
    })
}

fn nested(data: &Curve, x: &[f64], u: &[f64]) -> Option<Expr> {
    let last = x.len() - 1;
    for k in -3..=3 {
        let inv = |i: usize| (u[i] + f64::from(k) * PI).atan();
        let a = (inv(last) - inv(0)) / (x[last] - x[0]);
        let b = inv(0) - a * x[0];
        if !a.is_normal() || (1..last).any(|i| (inv(i) - (a * x[i] + b)).abs() > 1e-11) {
            continue;
        }
        let b = representative(b);
        if let Some(law) = data.replay(|n| (n(a) * Expr::sym(0) + n(b)).tan().tan()) {
            return Some(law);
        }
    }
    None
}

fn folded(data: &Curve, x: &[f64], u: &[f64], z: &[f64], carrier: bool) -> Option<Expr> {
    let basis = |t: f64| [1., t, t * t, t * t * t];
    let mut h = Mat::from_fn(x.len(), 4, |i, j| basis(x[i])[j]);
    let mut p = solve(&mut h, u)?;
    if x.iter().zip(u).any(|(&t, &v)| (dot(&basis(t), &p) - v).abs() > 1e-10) {
        return None;
    }
    let t = data.t();
    let bias = wrap(p[0]);
    for sheet in [None, Some(0), Some(1), Some(-1), Some(2), Some(-2)] {
        p[0] = bias + f64::from(sheet.unwrap_or(0)) * PI;
        let reflect = |q: f64| if sheet.is_some() { q.signum() } else { 1. };
        if t.iter().zip(z).any(|(&a, &b)| {
            let q = dot(&basis(a), &p);
            wrap(q - reflect(q) * b).abs() > 1e-3
        }) {
            continue;
        }
        let mut h = Mat::from_fn(t.len(), 4, |i, j| basis(t[i])[j]);
        let mut phase = Vec::with_capacity(t.len());
        for (row, &v) in h.row_iter().zip(z) {
            let q = dot(row, &p);
            phase.push(q + wrap(reflect(q) * v - q));
        }
        let c = solve(&mut h, &phase)?;
        if let Some(law) = data.replay(|n| {
            let x = Expr::sym(0);
            let q = Expr::sum(c.iter().enumerate().map(|(i, &v)| n(v) * x.powi(i as i64)));
            let q = if sheet.is_some() { q.abs() } else { q };
            if carrier { x * q.tan() } else { q.tan() }
        }) {
            return Some(law);
        }
    }
    None
}

fn local(data: &Curve, carrier: bool, squared: bool) -> Option<Expr> {
    let t = data.t();
    let z: Vec<_> = t
        .iter()
        .zip(&data.y)
        .map(|(&x, &y)| {
            let a = if carrier { y / x } else { y };
            if squared { a.sqrt().atan() } else { a.atan() }
        })
        .collect();
    if !all_finite(&z) {
        return None;
    }
    let width = (t.len() / 10).clamp(16, 48);
    let mut u = vec![0.; width];
    for start in (0..=t.len() - width).step_by(width / 2) {
        let x = &t[start..start + width];
        u.copy_from_slice(&z[start..start + width]);
        unwrap(&mut u);
        if !carrier {
            if let Some(law) = projective(data, x, &u, squared) {
                return Some(law);
            }
            if !squared && let Some(law) = nested(data, x, &u) {
                return Some(law);
            }
        }
        if !squared && let Some(law) = folded(data, x, &u, &z, carrier) {
            return Some(law);
        }
    }
    None
}

fn displaced(data: &Curve, root: bool) -> Option<Expr> {
    let x = data.t();
    let y = &data.y;
    let mut c = median(y);
    let mut b = 0.;
    let mut a = data.scale;
    let mut rhs = vec![0.; x.len()];
    let mut line = Mat::zeros(x.len(), 2);
    for _ in 0..6 {
        for i in 0..x.len() {
            rhs[i] = (y[i] - c - b * x[i]).abs();
        }
        a = median(&rhs);
        if !a.is_normal() {
            return None;
        }
        for i in 0..x.len() {
            let w = 1. / rhs[i].hypot(a);
            line.row_mut(i).copy_from_slice(&[w, w * x[i]]);
            rhs[i] = w * y[i];
        }
        let beta = solve(&mut line, &rhs)?;
        (c, b) = (beta[0], beta[1]);
    }
    let basis = |i: usize| {
        let t = if root { x[i].sqrt() } else { x[i] };
        [1., t, t * t, t.powi(3), t.powi(4)]
    };
    for i in 0..x.len() {
        rhs[i] = ((y[i] - c - b * x[i]) / a).atan();
    }
    unwrap(&mut rhs);
    let mut p = solve(&mut Mat::from_fn(x.len(), 5, |i, j| basis(i)[j]), &rhs)?;
    let mut jac = Mat::zeros(x.len(), 8);
    for _ in 0..12 {
        for i in 0..x.len() {
            let z = (y[i] - c - b * x[i]) / a;
            let d = 1. / (a * (1. + z * z));
            let f = basis(i);
            rhs[i] = wrap(z.atan() - dot(&f, &p));
            let row = jac.row_mut(i);
            row[..3].copy_from_slice(&[d, d * x[i], d * z]);
            row[3..].copy_from_slice(&f);
        }
        if max_abs(&rhs) < 1e-13 {
            let emit = |q: &[f64]| {
                data.replay(|n| {
                    let x = Expr::sym(0);
                    let t = if root { x.sqrt() } else { x.clone() };
                    let phase = n(representative(q[0])) + Expr::sum((1..5).map(|j| n(q[j]) * t.powi(j as i64)));
                    n(c) + n(b) * x + n(a) * phase.tan()
                })
            };
            let free: Vec<_> = (0..5).filter(|&j| j == 0 || (p[j] - p[j].round()).abs() > 1e-10).collect();
            if free.len() < 5 {
                let mut q: [f64; 5] = std::array::from_fn(|j| p[j].round());
                for &j in &free {
                    q[j] = 0.;
                }
                for (i, r) in rhs.iter_mut().enumerate() {
                    let v = basis(i);
                    *r += dot(&v, &p) - dot(&v, &q);
                }
                let mut h = Mat::from_fn(x.len(), free.len(), |i, j| basis(i)[free[j]]);
                if let Some(beta) = solve(&mut h, &rhs) {
                    for (&j, v) in free.iter().zip(beta) {
                        q[j] = v;
                    }
                    if let Some(law) = emit(&q) {
                        return Some(law);
                    }
                }
            }
            return emit(&p);
        }
        if dot(&rhs, &rhs) > 0.3 * x.len() as f64 {
            return None;
        }
        let step = solve(&mut jac, &rhs)?;
        c += step[0];
        b += step[1];
        a += step[2];
        for (v, s) in p.iter_mut().zip(&step[3..]) {
            *v += s;
        }
    }
    None
}

fn power_arc(data: &Curve, x: &[f64], y: &[f64], gain: f64, k: i32) -> Option<Expr> {
    let h = |i: usize| ((y[i] / gain).asin() + f64::from(k) * FRAC_PI_2).atan();
    let end = x.len() - 1;
    let mid = end / 2;
    let ratio = (h(mid) - h(0)) / (h(end) - h(0));
    let u = (x[mid] / x[0]).ln();
    let v = (x[end] / x[0]).ln();
    let (mut lo, mut hi) = (-8., 8.);
    for _ in 0..10 {
        let p: f64 = (lo + hi) / 2.;
        let r = if p == 0. { u / v } else { (p * u).exp_m1() / (p * v).exp_m1() };
        if r > ratio {
            lo = p;
        } else {
            hi = p;
        }
    }
    let p = (lo + hi).round() / 2.;
    if p == 0. {
        return None;
    }
    let mut a = (h(end) - h(0)) / (x[end].powf(p) - x[0].powf(p));
    let mut b = h(0) - a * x[0].powf(p);
    let mut amp = gain;
    let mut jac = Mat::zeros(x.len(), 3);
    let mut rhs = vec![0.; x.len()];
    for _ in 0..6 {
        for i in 0..x.len() {
            let z = y[i] / amp;
            let arg = z.asin() + f64::from(k) * FRAC_PI_2;
            let t = x[i].powf(p);
            jac.row_mut(i).copy_from_slice(&[t, 1., z / (amp * (1. - z * z).sqrt() * (1. + arg * arg))]);
            rhs[i] = arg.atan() - (a * t + b);
        }
        if max_abs(&rhs) > 0.002 {
            return None;
        }
        if max_abs(&rhs) < 1e-13 {
            let cot = (b.abs() - FRAC_PI_2).abs() < 1e-9;
            if cot || b.abs() < 1e-9 {
                b = if cot { FRAC_PI_2.copysign(b) } else { 0. };
                for i in 0..x.len() {
                    rhs[i] = (((y[i] / amp).asin() + f64::from(k) * FRAC_PI_2).atan() - b) / x[i].powf(p);
                }
                a = median(&rhs);
            }
            return data.replay(|n| {
                let t = n(a) * Expr::sym(0).pow(&constant(p));
                let arg = if cot { -t.tan().powi(-1) } else { (t + n(b)).tan() };
                let wave = match k.rem_euclid(4) {
                    0 => arg.sin(),
                    1 => -arg.cos(),
                    2 => -arg.sin(),
                    _ => arg.cos(),
                };
                n(amp) * wave
            });
        }
        let step = solve(&mut jac, &rhs)?;
        a += step[0];
        b += step[1];
        amp += step[2];
    }
    None
}

fn bounded(data: &Curve, peak: f64) -> Option<Expr> {
    if data.t()[0] <= 0. || data.reversals < 5 {
        return None;
    }
    for (x, y) in data.t().windows(9).zip(data.y.windows(9)) {
        let d = y[8] - y[0];
        if d.abs() < 0.1 * peak || y.windows(2).any(|w| (w[1] - w[0]) * d <= 0.) {
            continue;
        }
        for gain in [1., peak] {
            if gain < peak || gain > 2. * peak || max_abs(y) >= 0.99 * gain {
                continue;
            }
            for k in [0, 1, -1, 2, -2, 3, -3] {
                if let Some(law) = power_arc(data, x, y, gain, k) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn identify(data: &Curve) -> Option<Expr> {
    let peak = max_abs(&data.y);
    if peak < 4. * data.scale {
        return bounded(data, peak);
    }
    if data.y.iter().all(|&y| y >= 0.)
        && let Some(e) = local(data, false, true)
    {
        return Some(e);
    }
    local(data, false, false)
        .or_else(|| local(data, true, false))
        .or_else(|| displaced(data, false))
        .or_else(|| if data.t()[0] > 0. { displaced(data, true) } else { None })
}
