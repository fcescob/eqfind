use std::f64::consts::{FRAC_PI_2, PI};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{lstsq_gelsy, max_abs, median, ptp};
use eqfind_core::{Columns, Expr, Mat};

mod contacts;
mod reciprocal;
#[cfg(test)]
mod tests;

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 24 || !(ptp(y) > 0.) {
        return None;
    }
    let mut order: Vec<_> = (0..y.len()).collect();
    order.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
    let mut rank = vec![0; y.len()];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    let mut best = 0.23 * (y.len() * y.len()) as f64;
    let mut axis = None;
    let mut trend: Option<reciprocal::Trend> = None;
    for j in 0..x.cols() {
        for fold in [false, true] {
            let at = |i| if fold { x[(i, j)].abs() } else { x[(i, j)] };
            order.sort_unstable_by(|&i, &k| at(i).total_cmp(&at(k)).then_with(|| i.cmp(&k)));
            if at(order[0]) == at(order[y.len() - 1]) {
                continue;
            }
            if !fold
                && let Some(candidate) = reciprocal::scatter(x, y, j, &order)
                && trend.as_ref().is_none_or(|t| candidate.loss < t.loss)
            {
                trend = Some(candidate);
            }
            let jumps = order.windows(2).map(|p| rank[p[0]].abs_diff(rank[p[1]])).sum::<usize>();
            if (jumps as f64) < best {
                best = jumps as f64;
                axis = Some(j);
            }
        }
    }
    if let Some(j) = axis {
        let t: Vec<_> = x.row_iter().map(|row| row[j]).collect();
        if let Some(e) = transfer(x, &t, y, j).or_else(|| contacts::search(x, &t, y, j)) {
            return Some(e);
        }
    }
    reciprocal::search(x, y, trend?)
}

fn polish<const N: usize>(n: usize, mut p: [f64; N], eval: impl Fn(usize, [f64; N]) -> (f64, [f64; N])) -> Option<[f64; N]> {
    let mut a = Mat::zeros(n, N);
    let mut rhs = vec![0.; n];
    let mut bound = f64::INFINITY;
    let mut center = p;
    for _ in 0..28 {
        let mut loss = 0.;
        for (i, v) in rhs.iter_mut().enumerate() {
            let (r, jac) = eval(i, p);
            loss += r * r;
            *v = -r;
            a.row_mut(i).copy_from_slice(&jac);
        }
        if !(loss < bound) {
            if !bound.is_finite() {
                return None;
            }
            for k in 0..N {
                p[k] = (p[k] + center[k]) * 0.5;
            }
            if p == center {
                break;
            }
            continue;
        }
        if loss == 0. || loss > 0.99999 * bound {
            return Some(p);
        }
        bound = loss;
        center = p;
        let fit = lstsq_gelsy(&a, &rhs, Some(1e-13)).ok()?;
        if fit.rank != N {
            break;
        }
        for (v, d) in p.iter_mut().zip(fit.x) {
            *v += d;
        }
        if p == center {
            break;
        }
    }
    Some(center)
}

fn accepted(e: Expr, x: &Mat, y: &[f64]) -> Option<Expr> {
    let p = predict(&e, &Columns::new(x))?;
    (fvu(&p, y)? <= 1e-22).then_some(e)
}

fn sparse(v: f64, scale: f64) -> Expr {
    if v.abs() < scale * 1e-13 { Expr::zero() } else { constant(v) }
}

#[derive(Clone, Copy)]
struct Row {
    t: f64,
    h: f64,
    y: f64,
}

fn direction(rows: &[Row], wave: &[(f64, f64)]) -> Option<f64> {
    let (u, v) = wave[0];
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for (r, &(s, c)) in rows.iter().zip(wave) {
        let sign = (rows[0].h * r.h).signum();
        let a = sign * (s * u + c * v);
        let b = sign * (c * u - s * v);
        if b > 0. {
            lo = lo.max(-a / b);
        } else if b < 0. {
            hi = hi.min(-a / b);
        } else if a <= 0. {
            return None;
        }
        if hi <= lo {
            return None;
        }
    }
    let angle = v.atan2(u);
    let (left, right) = (angle + lo.atan(), angle + hi.atan());
    let mid = 0.5 * (left + right);
    let axis = FRAC_PI_2 * (mid / FRAC_PI_2).round();
    Some(if left < axis && axis < right { axis } else { mid })
}

#[derive(Default)]
struct Seed {
    score: f64,
    p: [f64; 4],
}

fn scan(rows: &[Row], peak: f64) -> (Seed, Seed) {
    let n = rows.len() as f64;
    let mean = rows.iter().map(|r| r.y).sum::<f64>() / n;
    let yy = rows.iter().map(|r| (r.y - mean).powi(2)).sum::<f64>();
    let mut wave = vec![(0., 0.); rows.len()];
    let (mut arc, mut log) = (Seed::default(), Seed::default());
    for k in 1..=144 {
        let w = k as f64 * (PI / 8.) / peak;
        let (mut u, mut v, mut uu, mut vv, mut uv, mut uy, mut vy) = (0., 0., 0., 0., 0., 0., 0.);
        for (r, pair) in rows.iter().zip(&mut wave) {
            *pair = (w * r.t).sin_cos();
            let (s, c) = (pair.0 * r.h, pair.1 * r.h);
            u += s;
            v += c;
            uu += s * s;
            vv += c * c;
            uv += s * c;
            uy += s * (r.y - mean);
            vy += c * (r.y - mean);
        }
        uu -= u * u / n;
        vv -= v * v / n;
        uv -= u * v / n;
        let det = uu * vv - uv * uv;
        if det > 1e-13 * uu * vv {
            let a = (uy * vv - vy * uv) / det;
            let b = (vy * uu - uy * uv) / det;
            let score = (a * uy + b * vy) / yy;
            if score > arc.score {
                arc = Seed { score, p: [w, a, b, mean - (a * u + b * v) / n] };
            }
        }
        let Some(theta) = direction(rows, &wave) else { continue };
        let (s, c) = theta.sin_cos();
        let (mut z, mut zz, mut zy) = (0., 0., 0.);
        for (r, &(u, v)) in rows.iter().zip(&wave) {
            let h = (r.h * (u * c + v * s)).abs().ln();
            z += h;
            zz += h * h;
            zy += h * (r.y - mean);
        }
        let a = zy / (zz - z * z / n);
        let score = a * zy / yy;
        if score > log.score {
            log = Seed { score, p: [w, theta, a, mean - a * (z / n - w.ln())] };
        }
    }
    (arc, log)
}

fn transfer(panel: &Mat, x: &[f64], y: &[f64], j: usize) -> Option<Expr> {
    let span = ptp(y);
    let mut rows: Vec<_> = x.iter().zip(y).map(|(&t, &y)| Row { t, h: 1., y }).collect();
    let middle = median(y);
    rows.sort_unstable_by(|a, b| (a.y - middle).abs().total_cmp(&(b.y - middle).abs()));
    for inverse in [false, true] {
        if inverse {
            rows.sort_unstable_by(|a, b| b.t.abs().total_cmp(&a.t.abs()));
            rows.truncate(rows.len() - rows.len() / 7);
            for r in &mut rows {
                r.t = r.t.recip();
            }
        }
        let count = if inverse { rows.len() } else { rows.len() - rows.len() / 6 };
        let rows = &mut rows[..count];
        let peak = rows.iter().map(|r| r.t.abs()).fold(0., f64::max);
        if !(peak > 0. && peak.is_finite()) {
            continue;
        }
        for power in [0, -1, 1] {
            if power != 0 && x.contains(&0.) {
                continue;
            }
            for r in rows.iter_mut() {
                r.h = r.t.powi(if inverse { -power } else { power });
            }
            let (arc, log) = scan(rows, peak);
            if log.score < 0.83 && arc.score < 0.92 {
                continue;
            }
            let var = Expr::sym(j);
            let t = if inverse { var.powi(-1) } else { var.clone() };
            let carrier = var.powi(i64::from(power));
            let render = |law: Expr| accepted(law, panel, y);
            if log.score > 0.83
                && let Some([w, theta, a, b]) = polish(rows.len(), log.p, |i, [w, theta, a, b]| {
                    let Row { t, h, y } = rows[i];
                    let (s, c) = (w * t + theta).sin_cos();
                    let v = (s * h / w).abs().ln();
                    let d = a * c / s;
                    (b + a * v - y, [t * d - a / w, d, v, 1.])
                })
            {
                let b = b - a * w.abs().ln();
                let (s, c) = theta.sin_cos();
                let sign = ((w * rows[0].t + theta).sin() * rows[0].h).signum();
                let phase = constant(w) * &t;
                let wave = sparse(sign * c, 1.) * phase.sin() + sparse(sign * s, 1.) * phase.cos();
                if let Some(e) = render(sparse(b, span) + constant(a) * (&carrier * wave).log()) {
                    return Some(e);
                }
            }
            if arc.score < 0.92 {
                continue;
            }
            let [w, u, v, b] = arc.p;
            let Some([w, u, v, b, r]) = polish(rows.len(), [w, u, v, b, (2. / span).powi(2)], |i, [w, u, v, b, r]| {
                let Row { t, h, y } = rows[i];
                let (s, c) = (w * t).sin_cos();
                let d = y - b;
                let z = r.sqrt() * d;
                let (f, df) = if z.abs() < 1e-4 {
                    (d * (1. - r * d * d / 6.), -d * d * d / 6.)
                } else {
                    let f = z.sin() / r.sqrt();
                    (f, (d * z.cos() - f) / (2. * r))
                };
                (h * (u * s + v * c) - f, [h * t * (u * c - v * s), h * s, h * c, z.cos(), -df])
            }) else {
                continue;
            };
            let q = r.sqrt();
            if !(q * span > 1e-5 && q * span <= PI + 1e-10) {
                continue;
            }
            let phase = constant(w) * t;
            let scale = q * u.hypot(v);
            let wave = sparse(q * u, scale) * phase.sin() + sparse(q * v, scale) * phase.cos();
            if let Some(e) = render(sparse(b, span) + constant(q.recip()) * (carrier * wave).asin()) {
                return Some(e);
            }
        }
    }
    None
}
