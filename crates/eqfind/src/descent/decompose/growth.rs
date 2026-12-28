use super::*;

fn polynomial(s: &Solver, z: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if d > 4 || z.len() <= d * d + d + 2 {
        return None;
    }
    let mut basis = s.axes.clone();
    for a in &s.axes {
        for b in &s.axes {
            basis.push(a * b.powi(2));
        }
    }
    let mut carriers = Vec::new();
    for u in &s.axes {
        for arg in [u.clone(), u.powi(2)] {
            carriers.extend([arg.sin(), arg.cos()]);
        }
    }
    let mut q = vec![0.; z.len()];
    for u in &s.axes {
        for v in &s.axes {
            if u == v {
                continue;
            }
            for w in &s.axes {
                for sign in [1i64, -1] {
                    if u == w {
                        continue;
                    }
                    let m = u * v * (u + sign * w);
                    for wave in &carriers {
                        let a = &m * wave;
                        for ((t, b), c) in q.iter_mut().zip(z).zip(s.cols.eval(&a)) {
                            *t = b / c;
                        }
                        if let Some(inner) = linear(&s.cols, &q, &basis) {
                            let law = a * inner;
                            if accepts(&s.cols, z, &law) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn modulated(s: &Solver, z: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if d > 7 || z.len() < 2 * d + 11 {
        return None;
    }
    for (i, a) in s.axes.iter().enumerate() {
        if !s.cols.col(i).iter().all(|v| *v > 0.) {
            continue;
        }
        let root = a.sqrt();
        let mut h = s.axes.clone();
        h.extend(s.axes.iter().map(|b| b * &root));
        let mut factors = Vec::new();
        for (j, u) in s.axes.iter().enumerate() {
            for (p, v) in s.axes[..j].iter().enumerate() {
                factors.push(u * v);
                for t in &s.axes[..=p] {
                    factors.push(u * v * t * a);
                }
                factors.push(u.powi(2) * v * a);
            }
        }
        for v in &s.axes {
            for wave in [v.sin(), v.cos()] {
                let m = &root * wave;
                let terms = factors.iter().map(|t| t * &m).collect();
                if let Some(law) = span::hidden_pair(s, z, &h, terms) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn decay(s: &Solver, z: &[f64]) -> Option<Expr> {
    if s.axes.len() > 4 {
        return None;
    }
    for x in &s.axes {
        for y in &s.axes {
            for gate in [x.cos(), x.sin()] {
                let r = y + gate;
                if !s.cols.eval(&r).iter().all(|v| *v > 0.) {
                    continue;
                }
                for u in &s.axes {
                    for c in [-2i64, -1, 1, 2] {
                        let w = u * r.sqrt() * (c * u).exp();
                        let v = s.cols.eval(&w);
                        let a = Mat::from_fn(z.len(), 2, |i, j| if j == 0 { 1. } else { v[i] });
                        if !a.is_finite() {
                            continue;
                        }
                        let Ok(fit) = lstsq_gelsy(&a, z, Some(1e-11)) else {
                            continue;
                        };
                        let k = fit.x[0].exp();
                        if (1e-10..1e10).contains(&k) && (1e-8..1e8).contains(&fit.x[1].abs()) {
                            let law = rational(k).log() + rational(fit.x[1]) * w;
                            if accepts(&s.cols, z, &law) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn denominator(s: &Solver, z: &[f64]) -> Option<Expr> {
    let mut roots = Vec::new();
    let mut rates = Vec::new();
    for (i, u) in s.axes.iter().enumerate() {
        let v = s.cols.col(i);
        if v.iter().all(|t| *t < 0.) {
            for w in &s.axes {
                roots.push((-u * w.powi(2)).sqrt());
            }
        }
        for (j, w) in s.axes.iter().enumerate() {
            if i != j && v.iter().zip(s.cols.col(j)).all(|(a, b)| a + b > 0.) {
                rates.push(u.exp() / (u + w).sqrt());
            }
        }
    }
    if roots.is_empty() || rates.is_empty() {
        return None;
    }
    for (i, u) in s.axes.iter().enumerate() {
        let target: Vec<_> = z.iter().zip(s.cols.col(i)).map(|(z, x)| x / z).collect();
        if !target.iter().all(|v| v.is_finite()) {
            continue;
        }
        let h: Vec<_> = s.axes.iter().cloned().chain(s.axes.iter().map(|v| u * v)).collect();
        let extras = roots.iter().cloned().chain(rates.iter().map(|v| u * v)).collect();
        if let Some(den) = span::hidden_pair(s, &target, &h, extras) {
            return Some(u / den);
        }
    }
    None
}

pub(super) fn propose(s: &Solver, y: &[f64], expand: impl FnOnce() -> (Mat, Vec<f64>)) -> Option<Expr> {
    let mut shifts = Vec::new();
    let mut add = |base: Expr, scale: Expr| {
        let a = s.cols.eval(&base);
        let n = a.iter().zip(y).filter(|(v, t)| (*v - *t).abs() < 1e-10 * (1. + v.abs())).count();
        if n > y.len() / 5 || (base.as_sym().is_some() && y.iter().zip(&a).all(|(t, v)| t <= v)) {
            shifts.push((n, base, scale));
        }
    };
    for (i, u) in s.axes.iter().enumerate() {
        add(u.clone(), Expr::one());
        if s.cols.col(i).iter().all(|v| *v > 0.) {
            add(u.sqrt(), Expr::one());
        }
        for (j, v) in s.axes.iter().enumerate() {
            if i >= j {
                add(u * v, Expr::one());
                add(2i64 * &(u * v), Expr::one());
            }
            if s.axes.len() <= 4 && i != j && !s.cols.col(j).contains(&0.) {
                add(-u / v, Expr::one() / v);
            }
        }
    }
    if shifts.is_empty() {
        return None;
    }
    shifts.sort_unstable_by_key(|t| std::cmp::Reverse(t.0));
    let large;
    let (x, y) = if shifts[0].0 > y.len() / 3 {
        large = expand();
        (&large.0, large.1.as_slice())
    } else {
        (s.x, y)
    };
    let cols = Columns::new(x);
    for (extinct, base, prefactor) in shifts.into_iter().take(3) {
        let initial = cols.eval(&base);
        let mut masks = vec![prefactor];
        if masks[0].is_one() && extinct > s.x.rows() / 5 {
            masks.extend(s.axes.iter().cloned());
        }
        for mask in masks {
            let m = cols.eval(&mask);
            let mut rows = Vec::new();
            let mut z = Vec::new();
            let mut sign = 0i64;
            for i in 0..y.len() {
                let r = y[i] - initial[i];
                if r.abs() < 1e-3 * (1. + initial[i].abs()) {
                    continue;
                }
                let t = r / m[i];
                if sign == 0 {
                    sign = if t > 0. { 1 } else { -1 };
                }
                if !(t * (sign as f64) > 0. && t.is_finite()) {
                    rows.clear();
                    break;
                }
                rows.push(i);
                z.push(t.abs().ln());
            }
            if rows.len() < 16 {
                continue;
            }
            let panel = x.select_rows(&rows);
            let sub = Solver { x: &panel, cols: Columns::new(&panel), axes: s.axes.clone(), full: s.full };
            let inner = if base.as_sym().is_some() && mask.is_one() {
                denominator(&sub, &z)
            } else if !mask.is_one() && s.axes.len() <= 4 {
                decay(&sub, &z)
            } else {
                polynomial(&sub, &z).or_else(|| modulated(&sub, &z))
            };
            if let Some(log) = inner {
                let law = &base + sign * &mask * log.exp();
                if accepts(&cols, y, &law) {
                    return Some(law);
                }
            }
        }
    }
    None
}
