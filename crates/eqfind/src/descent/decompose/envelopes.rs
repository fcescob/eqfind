use super::*;

fn slope(z: &[f64], a: &[f64]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for (&t, &v) in z.iter().zip(a) {
        if v == 0. {
            if t.abs() > 1. {
                return None;
            }
            continue;
        }
        let c = t / v;
        let width = 1.00000000001 / v.abs();
        lo = lo.max(c - width);
        hi = hi.min(c + width);
        if lo > hi {
            return None;
        }
    }
    (hi - lo < 0.03 && lo * hi > 0.).then_some((lo, hi))
}

fn shifts(s: &Solver, y: &[f64]) -> Option<Expr> {
    let mut z = vec![0.; y.len()];
    let mut w = vec![0.; y.len()];
    for (i, u) in s.axes.iter().enumerate() {
        let a = s.cols.col(i);
        for (j, v) in s.axes.iter().enumerate() {
            if i == j {
                continue;
            }
            let b = s.cols.col(j);
            if b.contains(&0.) {
                continue;
            }
            if a.iter().zip(b).all(|(a, b)| a / b > 0.) {
                for t in 0..z.len() {
                    z[t] = y[t] - a[t];
                    w[t] = (a[t] / b[t]).sqrt();
                }
                if let Some((lo, hi)) = slope(&z, &w) {
                    for q in 1..=16i64 {
                        let k = (((lo + hi) * 0.5).powi(2) * q as f64).round() as i64;
                        let gain = (k as f64 / q as f64).sqrt().copysign(lo);
                        if gain < lo || gain > hi {
                            continue;
                        }
                        let shift = u + (if gain < 0. { -1i64 } else { 1 }) * &(Expr::rat(k.into(), q.into()) * (u / v)).sqrt();
                        let t: Vec<_> = z.iter().zip(&w).map(|(z, w)| z - gain * w).collect();
                        if let Some(phase) = resonance::coupled(s, &t) {
                            let law = shift + phase;
                            if accepts(&s.cols, y, &law) {
                                return Some(law);
                            }
                        }
                        break;
                    }
                }
            }
            for k in 0..=j {
                let c = s.cols.col(k);
                for sign in [1i64, -1] {
                    if !(0..z.len()).all(|t| {
                        z[t] = y[t] - sign as f64 * a[t] / (b[t] * c[t]);
                        z[t].abs() <= 1. + 1e-10
                    }) {
                        continue;
                    }
                    if let Some(phase) = resonance::exponential(s, &z) {
                        let law = sign * u / (v * &s.axes[k]) + phase;
                        if accepts(&s.cols, y, &law) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        if a.contains(&0.) || y.iter().any(|v| *v < 0.) {
            continue;
        }
        for (j, b) in s.axes.iter().enumerate() {
            let g = s.cols.col(j);
            for (k, v) in s.axes.iter().enumerate() {
                let h = s.cols.col(k);
                for t in 0..z.len() {
                    z[t] = y[t] * y[t] / a[t] - g[t] * h[t];
                }
                let Some((lo, hi)) = slope(&z, g) else {
                    continue;
                };
                for q in [1., 10., 100., 1000.] {
                    let c = ((lo + hi) * q * 0.5).round() / q;
                    if c < lo || c > hi {
                        continue;
                    }
                    for sign in [1i64, -1] {
                        for t in 0..z.len() {
                            w[t] = sign as f64 * (z[t] - c * g[t]);
                        }
                        if let Some(wave) = resonance::linear_phase(s, &w) {
                            let law = (u * (b * (v + rational(c)) + sign * &wave)).sqrt();
                            if accepts(&s.cols, y, &law) {
                                return Some(law);
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    None
}

fn mixed(s: &Solver, y: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    let mut roots = Vec::new();
    for (i, u) in s.axes.iter().enumerate() {
        for (j, v) in s.axes.iter().enumerate() {
            if i == j {
                continue;
            }
            for (k, w) in s.axes.iter().enumerate() {
                if k == j || !(0..y.len()).all(|r| s.x[(r, i)] * (s.x[(r, j)] + s.x[(r, k)]) > 0.) {
                    continue;
                }
                roots.push((v.powi(2) / (u * (v + w))).sqrt());
            }
        }
    }
    if roots.is_empty() || d > 6 {
        return None;
    }
    let mut h = vec![Expr::one()];
    for (i, u) in s.axes.iter().enumerate() {
        h.push(u.clone());
        h.extend(s.axes[..=i].iter().map(|v| u * v));
    }
    if h.len() + 10 > y.len() {
        return None;
    }
    let terms = roots.into_iter().chain(s.axes.iter().map(|x| x.powi(-1))).collect::<Vec<_>>();
    for m in &s.axes {
        let extras = terms.iter().map(|t| t / m).collect();
        if let Some(law) = span::hidden_pair(s, y, &h, extras) {
            return Some(law);
        }
    }
    None
}

fn powers(s: &Solver, y: &[f64]) -> Option<Expr> {
    if s.axes.len() > 5 {
        return None;
    }
    let mut terms = Vec::new();
    for (i, u) in s.axes.iter().enumerate() {
        if !s.cols.col(i).iter().all(|v| *v > 0.) {
            continue;
        }
        for v in &s.axes {
            terms.push(v * u.powr(3, 2));
        }
    }
    if terms.is_empty() {
        return None;
    }
    for u in &s.axes {
        for v in &s.axes {
            if u != v {
                terms.push(u / (u.powi(2) + v));
            }
        }
    }
    for t in &s.axes {
        if let Some(law) = span::hidden_pair(s, y, &s.axes, terms.iter().map(|u| t * u).collect()) {
            return Some(law);
        }
    }
    None
}

pub(super) fn propose(s: &Solver, y: &[f64]) -> Option<Expr> {
    shifts(s, y).or_else(|| mixed(s, y)).or_else(|| powers(s, y))
}
