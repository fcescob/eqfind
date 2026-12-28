use super::*;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, norm, ptp, qr};

fn spread(z: &[f64]) -> bool {
    z.iter().any(|v| v.abs() >= 0.9) && ptp(z) >= 0.3
}

fn extract(r: &[f64], weight: &[f64]) -> Option<Vec<f64>> {
    let mut z = Vec::with_capacity(r.len());
    for (&a, &b) in r.iter().zip(weight) {
        let t = a / b;
        if !(t.abs() <= 1. + 2e-8) {
            return None;
        }
        z.push(t.clamp(-1., 1.));
    }
    spread(&z).then_some(z)
}

fn isolated(t: &[f64], u: &[f64], v: &[f64]) -> Option<f64> {
    let mut low: f64 = -64.;
    let mut high: f64 = 64.;
    for ((&a, &b), &s) in t.iter().zip(u).zip(v) {
        if s == 0. {
            return None;
        }
        if b == 0. {
            if (a * s).abs() > 1. + 1e-10 {
                return None;
            }
            continue;
        }
        let center = a / b;
        let half = (1. + 1e-10) / (s * b).abs();
        low = low.max(center - half);
        high = high.min(center + half);
        if low > high {
            return None;
        }
    }
    (1..=12).find_map(|q| {
        let q = q as f64;
        let a = (low * q).ceil();
        let b = (high * q).floor();
        (a == b && a != 0.).then_some(a / q)
    })
}

struct Feature {
    expr: Expr,
    values: Vec<f64>,
}

fn backgrounds(cols: &Columns, d: usize, n: usize) -> impl Iterator<Item = Feature> + '_ {
    std::iter::once(Feature { expr: Expr::one(), values: vec![1.; n] }).chain((0..d).map(|i| Feature { expr: axis(i), values: cols.col(i).to_vec() })).chain(
        (0..d)
            .filter(|&i| cols.col(i).iter().all(|&t| t > 0.))
            .map(|i| Feature { expr: axis(i).sqrt(), values: cols.col(i).iter().map(|t| t.sqrt()).collect() }),
    )
}

fn residual(x: &Mat, t: &[f64], coef: &[f64]) -> Option<(Vec<f64>, Expr)> {
    let mut slopes: Vec<_> = coef.iter().map(|a| a.round()).collect();
    if slopes.iter().any(|a| !a.is_finite() || a.abs() > 64.) {
        return None;
    }
    let last = x.cols() - 1;
    slopes[last] = 0.;
    let mut r = Vec::with_capacity(t.len());
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for (row, &z) in x.row_iter().zip(t) {
        let a = z - dot(row, &slopes);
        lo = lo.max(a - 1. - 1e-8);
        hi = hi.min(a + 1. + 1e-8);
        if lo.ceil() > hi.floor() {
            return None;
        }
        r.push(a);
    }
    slopes[last] = coef[last].round().clamp(lo.ceil(), hi.floor());
    for v in &mut r {
        *v -= slopes[last];
    }
    let base = Expr::sum(slopes.iter().enumerate().filter(|(_, c)| **c != 0.).map(|(i, &c)| {
        let c = Expr::int(c as i128);
        if i + 1 == x.cols() { c } else { c * axis(i) }
    }));
    Some((r, base))
}

fn affine(design: &Mat, y: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let coef = lstsq_gelsy(design, y, Some(1e-12)).ok()?.x;
    let residual = design.row_iter().zip(y).map(|(row, t)| t - dot(row, &coef)).collect();
    Some((coef, residual))
}

pub(super) fn visit<T>(x: &Mat, y: &[f64], cols: &Columns, mut test: impl FnMut(Wave) -> Option<T>) -> Option<T> {
    let (n, d) = x.shape();
    let design = Mat::hstack(&[x, &Mat::filled(n, 1, 1.)]);
    let trend = qr(&design).0.t();
    let detrended = |v: &[f64]| {
        let mut v = v.to_vec();
        for q in trend.row_iter() {
            axpy(-dot(q, &v), q, &mut v);
        }
        v
    };
    let mut modulations = Vec::new();
    for j in 0..d {
        for f in [Fun::Sin, Fun::Cos] {
            modulations.push(Feature { expr: function(f, axis(j)), values: cols.col(j).iter().map(|&a| f.apply(a)).collect() });
        }
    }
    for unit in backgrounds(cols, d, n) {
        if unit.values.contains(&0.) {
            continue;
        }
        let t: Vec<_> = y.iter().zip(&unit.values).map(|(a, b)| a / b).collect();
        if !t.iter().all(|v| v.is_finite()) {
            continue;
        }
        for i in 0..d {
            for j in 0..d {
                let (u, v) = (cols.col(i), cols.col(j));
                let Some(c) = isolated(&t, u, v) else { continue };
                let z: Vec<_> = t.iter().zip(u).zip(v).map(|((&a, &b), &s)| ((a - c * b) * s).clamp(-1., 1.)).collect();
                if spread(&z)
                    && let Some(law) = test(Wave { base: &unit.expr * scale(c, axis(i)), gain: &unit.expr / axis(j), z, squared: false })
                {
                    return Some(law);
                }
            }
        }
        let budget = (n as f64).sqrt() * (1. + 1e-9);
        let excess = |size: f64| size > budget * budget * (1. + 1e-6) + 1e-10 * dot(&t, &t);
        let off = detrended(&t);
        let leak = dot(&off, &off);
        if excess(leak) && !unit.expr.is_one() {
            continue;
        }
        let Some((coef, rem)) = affine(&design, &t) else { continue };
        if norm(&rem) <= budget
            && let Some((z, base)) = residual(&design, &t, &coef)
            && spread(&z)
            && let Some(law) = test(Wave { base: &unit.expr * base, gain: unit.expr.clone(), z, squared: false })
        {
            return Some(law);
        }
        if !unit.expr.is_one() {
            continue;
        }
        let energy = dot(&rem, &rem);
        for i in 0..d {
            let u = cols.col(i);
            let square = Feature { expr: axis(i), values: u.to_vec() };
            for m in std::iter::once(&square).chain(&modulations) {
                let product: Vec<_> = u.iter().zip(&m.values).map(|(a, b)| a * b).collect();
                let v = detrended(&product);
                let size = dot(&v, &v);
                if size > 1e-10 * dot(&product, &product) && excess(leak - dot(&off, &v).powi(2) / size) {
                    continue;
                }
                let Some((shift, v)) = affine(&design, &product) else { continue };
                let size = dot(&v, &v);
                let cov = dot(&rem, &v);
                if size <= 1e-16 || energy - cov * cov / size > budget * budget {
                    continue;
                }
                let rate = (cov / size).round();
                if rate == 0. || rate.abs() > 64. {
                    continue;
                }
                let beta: Vec<_> = coef.iter().zip(shift).map(|(a, b)| a - rate * b).collect();
                let target: Vec<_> = t.iter().zip(product).map(|(a, b)| a - rate * b).collect();
                let Some((z, base)) = residual(&design, &target, &beta) else { continue };
                let base = base + Expr::int(rate as i128) * axis(i) * &m.expr;
                if m.expr.as_sym().is_none()
                    && let Some(mut w) = extract(&z, &m.values)
                {
                    let sign = if w.iter().all(|&v| v <= 2e-8) { -1. } else { 1. };
                    let squared = w.iter().all(|&v| sign * v >= -2e-8);
                    if sign < 0. {
                        for t in &mut w {
                            *t = -*t;
                        }
                    }
                    if let Some(law) = test(Wave { base: base.clone(), gain: scale(sign, m.expr.clone()), z: w, squared }) {
                        return Some(law);
                    }
                }
                if spread(&z)
                    && let Some(law) = test(Wave { base, gain: Expr::one(), z, squared: false })
                {
                    return Some(law);
                }
            }
        }
    }
    None
}
