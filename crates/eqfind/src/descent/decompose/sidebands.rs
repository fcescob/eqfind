use super::*;
use std::f64::consts::{FRAC_PI_2, TAU};

fn bounds(z: &[f64], m: &[f64], a: &[f64], b: &[f64], sine: bool) -> Vec<(f64, f64)> {
    let mut current = vec![(-8., 8.)];
    let mut next = Vec::new();
    let offset = if sine { FRAC_PI_2 } else { 0. };
    for i in 0..z.len() {
        if m[i].abs() < 1.01 || b[i].abs() < 1e-8 {
            continue;
        }
        let t = z[i] / (m[i] + 1.);
        let u = z[i] / (m[i] - 1.);
        let lo = t.max(u).clamp(-1., 1.).acos();
        let hi = t.min(u).clamp(-1., 1.).acos();
        next.clear();
        for (start, end) in current.drain(..) {
            let center = a[i] - offset;
            let l = (center + b[i] * start) / TAU;
            let r = (center + b[i] * end) / TAU;
            if (l - r).abs() > 100. {
                continue;
            }
            for k in (l.min(r) - 0.5).ceil() as i32..=(l.max(r) + 0.5).floor() as i32 {
                let c = k as f64 * TAU - center;
                for sign in [1., -1.] {
                    let x = (c + sign * lo) / b[i];
                    let y = (c + sign * hi) / b[i];
                    let left = start.max(x.min(y) - 1e-11);
                    let right = end.min(x.max(y) + 1e-11);
                    if left <= right {
                        next.push((left, right));
                    }
                }
            }
        }
        if next.is_empty() || next.len() > 128 {
            return Vec::new();
        }
        std::mem::swap(&mut current, &mut next);
    }
    current
}

fn interior(lo: f64, hi: f64) -> Option<f64> {
    for q in [1., 2., 3., 4., 5., 10., 20., 25., 50., 100., 1000.] {
        let t = (((lo + hi) * 0.5) * q).round() / q;
        if t >= lo && t <= hi {
            return Some(t);
        }
    }
    None
}

fn affine_wave(s: &Solver, y: &[f64], drive: &Expr) -> Option<Expr> {
    let x = s.cols.eval(drive);
    let i = y.iter().position(|v| v.abs() < 0.97)?;
    let j = (0..x.len()).filter(|&j| y[j].abs() < 0.97 && (x[j] - x[i]).abs() > 0.1).min_by_key(|&j| ((x[j] - x[i]).abs() - 1.).abs().to_bits())?;
    for sine in [true, false] {
        let offset = if sine { FRAC_PI_2 } else { 0. };
        for first in [1., -1.] {
            let a = offset + first * y[i].acos();
            for second in [1., -1.] {
                for k in -3..=3 {
                    let b = offset + second * y[j].acos() + k as f64 * TAU;
                    let rate = (b - a) / (x[j] - x[i]);
                    let shift = a - x[i] * rate;
                    if !x.iter().zip(y).all(|(t, v)| ((rate * t + shift - offset).cos() - v).abs() < 1e-7) {
                        continue;
                    }
                    let mut offset = shift - TAU * (shift / TAU).round();
                    let mut rate = rate;
                    if sine && offset.abs() > FRAC_PI_2 {
                        offset = offset.signum() * std::f64::consts::PI - offset;
                        rate = -rate;
                    }
                    let arg = rational(rate) * drive + rational(offset);
                    let law = if sine { arg.sin() } else { arg.cos() };
                    if s.cols.eval(&law).iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-8) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

fn side(s: &Solver, z: &[f64]) -> Option<Expr> {
    for x in &s.axes {
        for carrier in [x.cos(), x.sin()] {
            let r: Vec<_> = z.iter().zip(s.cols.eval(&carrier)).map(|(z, w)| z / w).collect();
            if !r.iter().all(|v| v.abs() < 1. + 1e-7) {
                continue;
            }
            for (i, u) in s.axes.iter().enumerate() {
                for v in &s.axes[..i] {
                    for t in [u - v, u + v] {
                        if let Some(w) = affine_wave(s, &r, &t) {
                            return Some(carrier * w);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(s: &Solver, y: &[f64]) -> Option<Expr> {
    if max_abs(y) < 1. || max_abs(s.x.as_slice()) > 100. {
        return None;
    }
    for (i, u) in s.axes.iter().enumerate() {
        let a = s.cols.col(i);
        for (j, m) in s.axes.iter().enumerate() {
            let b = s.cols.col(j);
            if !y.iter().zip(a).zip(b).all(|((y, a), b)| (y - a).abs() < 1. + b.abs() + 1e-10) || b.iter().filter(|v| v.abs() > 1.1).count() < 8 {
                continue;
            }
            let z: Vec<_> = y.iter().zip(a).map(|(y, x)| y - x).collect();
            for (k, v) in s.axes.iter().enumerate() {
                for (l, w) in s.axes.iter().enumerate() {
                    if k == l {
                        continue;
                    }
                    for sine in [false, true] {
                        for (lo, hi) in bounds(&z, b, s.cols.col(k), s.cols.col(l), sine) {
                            let Some(rate) = interior(lo, hi) else {
                                continue;
                            };
                            let arg = v + rational(rate) * w;
                            let main = if sine { arg.sin() } else { arg.cos() };
                            let r: Vec<_> = z.iter().zip(s.cols.eval(&main)).zip(b).map(|((v, t), m)| v / t - m).collect();
                            if r.iter().all(|v| v.abs() < 1. + 1e-8)
                                && let Some(sub) = side(s, &r)
                            {
                                let law = u + (m + sub) * main;
                                if accepts(&s.cols, y, &law) {
                                    return Some(law);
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
