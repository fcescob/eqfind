use super::{Expr, Link, Mat, ORDER, PI, Pair, Trace, dot, fit, solve};
use eqfind_core::linalg::eigh;

pub(super) fn logarithm(trace: &Trace<'_>, pair: Pair) -> Option<Expr> {
    let (x, y) = (trace.data.x, trace.data.y);
    let Pair { i, j, k, q } = pair;
    let n = y.len();
    let mut gram = Mat::zeros(n, 9);
    let mut modes = Mat::zeros(n, 4);
    let mut target = vec![0.; n];
    for (l, r) in x.row_iter().enumerate() {
        let (s, c) = (k * r[i]).sin_cos();
        let (h, g) = (q * r[j]).sin_cos();
        modes.row_mut(l).copy_from_slice(&[c, s, g, h]);
        gram.row_mut(l).copy_from_slice(&[1., c * c - s * s, 2. * s * c, g * g - h * h, 2. * g * h, c * g, c * h, s * g, s * h]);
        target[l] = ((y[l] - trace.slope * r[trace.trend] - trace.origin) / trace.scale).exp();
    }
    let moments = solve(&mut gram, &target.iter().map(|t| t * t).collect::<Vec<_>>())?;
    let mut h = Mat::zeros(4, 4);
    for d in [0, 2] {
        h[(d, d)] = moments[d + 1];
        h[(d + 1, d + 1)] = -moments[d + 1];
        h[(d + 1, d)] = moments[d + 2];
    }
    for a in 0..2 {
        for b in 0..2 {
            h[(2 + b, a)] = 0.25 * moments[5 + 2 * a + b];
        }
    }
    let (_, vectors) = eigh(&h).ok()?;
    let top = vectors.col(3);
    for (t, r) in target.iter_mut().zip(modes.row_iter()) {
        *t *= dot(&top, r).signum();
    }
    let weights = solve(&mut modes, &target)?;
    let start = [trace.scale.recip(), trace.slope / trace.scale, weights[0], weights[1], weights[2], weights[3], k, q];
    let [a, b, c, s, g, h, k, q] = fit(n, 15, start, |l, [a, b, c, s, g, h, k, q]| {
        let (u, v, w) = (x[(l, i)], x[(l, j)], x[(l, trace.trend)]);
        let z = y[l] - trace.origin;
        let r = (a * z - b * w).exp();
        let (si, co) = (k * u).sin_cos();
        let (sv, cv) = (q * v).sin_cos();
        let sum = c * co + s * si + g * cv + h * sv;
        let sign = sum.signum();
        (r - sum.abs(), [-r * z, r * w, sign * co, sign * si, sign * cv, sign * sv, sign * u * (s * co - c * si), sign * v * (h * cv - g * sv)])
    })?;
    if !(a * trace.scale > 0.05) {
        return None;
    }
    trace.data.finish(|num| {
        let u = num(k) * Expr::sym(i);
        let v = num(q) * Expr::sym(j);
        let gain = (a * trace.origin).exp();
        let inner = num(c * gain) * u.cos() + num(s * gain) * u.sin() + num(g * gain) * v.cos() + num(h * gain) * v.sin();
        num(b / a) * Expr::sym(trace.trend) + num(1. / a) * inner.abs().log()
    })
}

const WIDTH: usize = 2 * ORDER + 1;

fn harmonics(phase: f64) -> [f64; WIDTH] {
    let mut row = [1.; WIDTH];
    let (s, c) = phase.sin_cos();
    let (mut u, mut v) = (c, s);
    for pair in row[1..].as_chunks_mut::<2>().0 {
        pair[0] = u;
        pair[1] = v;
        (u, v) = (c * u - s * v, s * u + c * v);
    }
    row
}

fn reflection(tensor: &Mat, transpose: bool) -> f64 {
    let mut contrast = [0.; WIDTH];
    let at = |i, j| if transpose { tensor[(j, i)] } else { tensor[(i, j)] };
    for n in 0..ORDER {
        for j in 0..WIDTH {
            let (c, s) = (at(2 * n + 1, j), at(2 * n + 2, j));
            let w = if j == 0 { 1. } else { 2. };
            contrast[2 * n + 1] += w * (c * c - s * s);
            contrast[2 * n + 2] -= 2. * w * c * s;
        }
    }
    let mut best = f64::NEG_INFINITY;
    let mut result = 0.;
    for i in -30..30 {
        let phase = PI * f64::from(i) / 60.;
        let score = dot(&contrast, &harmonics(2. * phase));
        if score > best {
            best = score;
            result = phase;
        }
    }
    result
}

type Params = [f64; 8];

pub(super) fn angular(trace: &Trace<'_>, pair: Pair) -> Option<Expr> {
    let (x, y) = (trace.data.x, trace.data.y);
    let Pair { i, j, k, q } = pair;
    let linear = matches!(trace.link, Link::Modulated);
    let mut tensor = Mat::zeros(WIDTH, WIDTH);
    for (r, &z) in x.row_iter().zip(&trace.z) {
        let a = harmonics(k * r[i]);
        let b = harmonics(q * r[j]);
        for (m, &v) in a.iter().enumerate() {
            super::axpy(z * v, &b, tensor.row_mut(m));
        }
    }
    let phi = if linear { 0. } else { reflection(&tensor, false) };
    let psi = reflection(&tensor, true);
    let samples: Vec<_> = x
        .row_iter()
        .zip(y)
        .map(|(r, &y)| {
            let t = if linear { k * r[i] } else { (k * r[i] + phi).cos() };
            let z = if linear { y - trace.slope * r[trace.trend] } else { y };
            (t, (q * r[j] + psi).cos(), z)
        })
        .collect();
    let mut seeds = Vec::new();
    for a in 0..if linear { 1 } else { 6 } {
        let b = if linear { 1. } else { 0.65 + 0.9 * f64::from(a) };
        for h in -6_i32..=6 {
            if h == 0 {
                continue;
            }
            let c = f64::from(h.signum()) * (0.65 + 0.9 * f64::from(h.abs() - 1));
            let (mut cc, mut ss, mut cs, mut u, mut v) = (0., 0., 0., 0., 0.);
            for &(f, g, z) in &samples {
                let (s, t) = (b * f + c * g).sin_cos();
                cc += t * t;
                ss += s * s;
                cs += s * t;
                u += z * t;
                v += z * s;
            }
            let det = cc * ss - cs * cs;
            if !det.is_normal() {
                continue;
            }
            let p = (u * ss - v * cs) / det;
            let r = (v * cc - u * cs) / det;
            let start = [p.hypot(r), if linear { trace.slope } else { b }, c, k, q, phi, psi, (-r).atan2(p)];
            seeds.push((u * p + v * r, start));
        }
    }
    seeds.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let eval = |l: usize, [h, b, c, k, q, phi, psi, t]: Params| {
        let (u, v, w) = (x[(l, i)], x[(l, j)], x[(l, trace.trend)]);
        let (s, g) = (q * v + psi).sin_cos();
        let (angle, shift, dx, db, dp) = if linear {
            (k * u, b * w + phi, u, w, 1.)
        } else {
            let (si, co) = (k * u + phi).sin_cos();
            (b * co, 0., -b * si * u, co, -b * si)
        };
        let (si, co) = (angle + c * g + t).sin_cos();
        let r = -h * si;
        let dg = -c * s * r;
        (y[l] - (h * co + shift), [co, if linear { db } else { r * db }, r * g, r * dx, dg * v, if linear { dp } else { r * dp }, dg, r])
    };
    for (_, seed) in seeds.into_iter().take(3) {
        let n = y.len().min(160);
        let Some(p) = fit(n, 13, seed, eval) else { continue };
        if (0..n).any(|l| eval(l, p).0.abs() > 1e-6 * trace.data.size) {
            continue;
        }
        let [h, b, c, k, q, phi, psi, t] = fit(y.len(), 5, p, eval)?;
        let tiny = |num: fn(f64) -> Expr, x: f64| if x.abs() < 1e-13 { Expr::zero() } else { num(x) };
        if let Some(law) = trace.data.finish(|num| {
            let x = num(k) * Expr::sym(i);
            let u = if linear { x } else { num(b) * (x + tiny(num, phi)).cos() };
            let v = num(c) * (num(q) * Expr::sym(j) + tiny(num, psi)).cos();
            let wave = num(h) * (u + v + tiny(num, t)).cos();
            if linear { wave + num(b) * Expr::sym(trace.trend) + tiny(num, phi) } else { wave }
        }) {
            return Some(law);
        }
    }
    None
}
