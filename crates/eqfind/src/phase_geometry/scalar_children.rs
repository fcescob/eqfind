use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eqfind_core::Node;

use super::{Expr, Mat, finish, max_abs, median, solve};

type Row = (f64, f64);

struct Trace<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: f64,
    axis: usize,
}

impl Trace<'_> {
    fn finish(&self, law: impl Fn(fn(f64) -> Expr, Expr) -> Expr) -> Option<Expr> {
        finish(self.x, self.y, self.scale, |n| law(n, Expr::sym(self.axis)))
    }
}

fn loss(rows: &[Row], best: f64, f: impl Fn(f64) -> f64) -> f64 {
    let mut sum = 0.;
    for &(x, y) in rows.iter().rev() {
        sum += (f(x) - y).powi(2);
        if sum >= best {
            break;
        }
    }
    sum
}

fn neighbors(x: f64, steps: i32) -> impl Iterator<Item = f64> {
    let (mut lo, mut hi) = (x, x);
    std::iter::once(x).chain((0..steps).flat_map(move |_| {
        lo = lo.next_down();
        hi = hi.next_up();
        [lo, hi]
    }))
}

#[derive(Clone, Copy)]
struct Wave {
    cosine: bool,
    sign: f64,
}

impl Wave {
    fn jet(self, t: f64) -> (f64, f64) {
        let (s, c) = t.sin_cos();
        let (v, d) = if self.cosine { (c, -s) } else { (s, c) };
        (self.sign * v, self.sign * d)
    }

    fn value(self, t: f64) -> f64 {
        self.sign * if self.cosine { t.cos() } else { t.sin() }
    }

    fn expr(self, t: Expr) -> Expr {
        let y = if self.cosine { t.cos() } else { t.sin() };
        if self.sign < 0. { -y } else { y }
    }

    fn detect(rows: &[Row], phase: impl Fn(f64) -> f64) -> Option<Self> {
        let (x, y) = rows[rows.len() / 2];
        let (s, c) = phase(x).sin_cos();
        for (cosine, v) in [(true, c), (false, s)] {
            if (v.abs() - y.abs()).abs() > 0.01 {
                continue;
            }
            for sign in [1., -1.] {
                let wave = Self { cosine, sign };
                if (1..=8).all(|i| {
                    let (u, t) = rows[i * rows.len() / 9];
                    (wave.value(phase(u)) - t).abs() < 0.01
                }) {
                    return Some(wave);
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Gap {
    mid: f64,
    width: f64,
    lifts: [f64; 4],
}

impl Gap {
    fn new(pair: &[Row]) -> Self {
        let (x, a) = pair[0];
        let (z, b) = pair[1];
        let (a, b) = (a.acos(), b.acos());
        let (d, s) = ((a - b).abs(), a + b);
        Self { mid: 0.5 * (x + z), width: (z - x).abs(), lifts: [d, TAU - d, s, TAU - s] }
    }

    fn speeds(self, turns: usize) -> impl Iterator<Item = f64> {
        (0..turns).flat_map(move |k| self.lifts.map(|a| (a + TAU * k as f64) / self.width))
    }
}

fn nearest(rows: &[Row], apart: impl Fn(f64) -> bool) -> Option<Gap> {
    let width = |p: &[Row]| (p[1].0 - p[0].0).abs();
    rows.windows(2).filter(|p| width(p).is_normal() && apart(0.5 * (p[0].0 + p[1].0))).min_by(|a, b| width(a).total_cmp(&width(b))).map(Gap::new)
}

fn transformed(trace: &Trace<'_>, rows: &[Row], logarithm: bool, reciprocal: bool) -> Option<Expr> {
    let coordinate = |x: f64| if logarithm { x.ln() } else { x };
    let mut chart = Vec::with_capacity(rows.len());
    for &(x, y) in rows {
        let u = coordinate(x);
        let z = if reciprocal { 1. / u } else { u };
        if !z.is_finite() {
            return None;
        }
        chart.push((z, y));
    }
    let gap = nearest(&chart, |_| true)?;
    for mut c in gap.speeds(1024) {
        let Some(wave) = Wave::detect(&chart, |z| c * z) else { continue };
        for _ in 0..3 {
            let mut lifts = Vec::with_capacity(rows.len());
            for &(z, y) in &chart {
                let (v, d) = wave.jet(c * z);
                if d.abs() > 0.25 && z != 0. {
                    lifts.push(c + (y - v) / (z * d));
                }
            }
            if lifts.is_empty() {
                break;
            }
            c = median(&lifts);
        }
        let mut best = f64::INFINITY;
        let mut fit = (c, 1);
        for b in (1..=if reciprocal { 127 } else { 1 }).step_by(2) {
            for a in neighbors(c * f64::from(b), 2) {
                let e = loss(rows, best, |x| {
                    let u = coordinate(x);
                    wave.value(if reciprocal { a / (f64::from(b) * u) } else { a * u })
                });
                if e < best {
                    best = e;
                    fit = (a, b);
                }
            }
        }
        let (a, b) = fit;
        if let Some(expr) = trace.finish(|n, x| {
            let u = if logarithm { x.log() } else { x };
            let phase = if b != 1 {
                let den = Expr::int(b.into()) * u;
                let inverse = Expr::raw(Node::Pow(den, Expr::int(-1)));
                Expr::raw(Node::Mul(Box::new([n(a), inverse])))
            } else if reciprocal {
                n(a) / u
            } else {
                n(a) * u
            };
            wave.expr(phase)
        }) {
            return Some(expr);
        }
    }
    None
}

fn refine_exponential(trace: &Trace<'_>, rows: &[Row], wave: Wave, mut c: f64, mut r: f64) -> Option<Expr> {
    let mut j = Mat::zeros(rows.len(), 2);
    let mut residual = vec![0.; rows.len()];
    for _ in 0..6 {
        for (i, &(x, y)) in rows.iter().enumerate() {
            let e = (r * x).exp();
            let (v, d) = wave.jet(c * e);
            residual[i] = y - v;
            j[(i, 0)] = d * e;
            j[(i, 1)] = d * c * e * x;
        }
        let step = solve(&mut j, &residual)?;
        let next = (c + step[0], r + step[1]);
        if next == (c, r) {
            break;
        }
        (c, r) = next;
    }
    let mut best = f64::INFINITY;
    let mut fit = (c, r, 0.);
    for h in [0., c.ln().round()] {
        for k in neighbors(r, 8) {
            for a in neighbors(c / h.exp(), 3) {
                let e = loss(rows, best, |x| wave.value(a * (k * x + h).exp()));
                if e < best {
                    best = e;
                    fit = (a, k, h);
                }
            }
        }
    }
    let (a, k, h) = fit;
    trace.finish(|n, x| wave.expr(Expr::float(a) * (Expr::float(k) * x + n(h)).exp()))
}

fn exponential(trace: &Trace<'_>, rows: &[Row]) -> Option<Expr> {
    let width = rows.last()?.0 - rows[0].0;
    let a = nearest(rows, |_| true)?;
    let b = nearest(rows, |t| (t - a.mid).abs() > 0.25 * width)?;
    for u in a.speeds(4) {
        for v in b.speeds(4) {
            let distance = b.mid - a.mid;
            let mut r = (v / u).ln() / distance;
            if !(r.abs() * width < -f64::EPSILON.ln()) || r == 0. {
                continue;
            }
            let sinhc = |t: f64| if t == 0. { 1. } else { t.sinh() / t };
            for _ in 0..2 {
                r = ((v / u) * sinhc(r * a.width / 2.) / sinhc(r * b.width / 2.)).ln() / distance;
            }
            let c = u / (r.abs() * (r * a.mid).exp() * sinhc(r * a.width / 2.));
            if let Some(wave) = Wave::detect(rows, |x| c * (r * x).exp())
                && let Some(expr) = refine_exponential(trace, rows, wave, c, r)
            {
                return Some(expr);
            }
        }
    }
    None
}

type Nested = [f64; 5];

fn nested_value([a, b, c, r, d]: Nested, x: f64) -> f64 {
    a * (b * (c * (r * x).exp() + d).sin()).cos()
}

fn refine_nested(rows: &[Row], mut p: Nested) -> Option<Nested> {
    let mut j = Mat::zeros(rows.len(), 5);
    let mut residual = vec![0.; rows.len()];
    let mut best = loss(rows, f64::INFINITY, |x| nested_value(p, x));
    for _ in 0..16 {
        let [a, b, c, r, d] = p;
        for (i, &(x, y)) in rows.iter().enumerate() {
            let w = (r * x).exp();
            let (s, h) = (c * w + d).sin_cos();
            let (sn, cs) = (b * s).sin_cos();
            let dg = -a * sn;
            let dt = dg * b * h;
            j.row_mut(i).copy_from_slice(&[cs, dg * s, dt * w, dt * w * c * x, dt]);
            residual[i] = y - a * cs;
        }
        let step = solve(&mut j, &residual)?;
        let mut alpha = 1.;
        let previous = best;
        for _ in 0..6 {
            let q = std::array::from_fn(|i| p[i] + alpha * step[i]);
            let e = loss(rows, best, |x| nested_value(q, x));
            if e < best {
                best = e;
                p = q;
                break;
            }
            alpha *= 0.5;
        }
        if previous == best {
            break;
        }
    }
    Some(p)
}

fn polish_nested(trace: &Trace<'_>, rows: &[Row], direction: f64, seed: Nested) -> Option<Expr> {
    let end = rows.partition_point(|&(x, _)| seed[2] * (seed[3] * x).exp() < 32. * PI);
    let [a, b, c, r, d] = refine_nested(&rows[..end], seed)?;
    let mut best = f64::INFINITY;
    let mut fit = seed;
    for k in neighbors(r, 2) {
        for gain in neighbors(c, 6) {
            for branch in [0., -1., 1., -2., 2., -3., 3.] {
                let p = [a, b, gain, k, d + branch * PI];
                let e = loss(rows, best, |x| nested_value(p, x));
                if e < best {
                    best = e;
                    fit = p;
                }
            }
        }
    }
    let [a, b, c, r, d] = fit;
    trace.finish(|n, x| {
        let clock = Expr::float(c) * (Expr::float(direction * r) * x).exp() + Expr::float(d);
        n(a) * (n(b) * clock.sin()).cos()
    })
}

fn nested(trace: &Trace<'_>, rows: &[Row], direction: f64, height: f64) -> Option<Expr> {
    let limit = rows[0].1;
    let delta = |y: f64| (y - limit).abs() / height;
    let open = rows.iter().position(|&(_, y)| delta(y) > 0.01)?;
    let start = rows[..open].iter().position(|&(_, y)| delta(y) > 1e-5)?;
    if start < 4 || open - start < 5 {
        return None;
    }
    let tail = &rows[start..open];
    let mx = tail.iter().map(|p| p.0).sum::<f64>() / tail.len() as f64;
    let mut slope = 0.;
    let mut spread = 0.;
    let mut mean = 0.;
    for &(x, y) in tail {
        let t = delta(y).ln();
        mean += t;
        slope += (x - mx) * t;
        spread += (x - mx).powi(2);
    }
    let r = slope / spread;
    mean /= tail.len() as f64;
    if !(r > 0.) || tail.iter().any(|&(x, y)| (delta(y).ln() - mean - r * (x - mx)).abs() > 0.25) {
        return None;
    }
    let turns = rows.windows(3).enumerate().skip(open.saturating_sub(1)).filter_map(|(i, w)| ((w[2].1 - w[1].1) * (w[1].1 - w[0].1) < 0.).then_some(i + 1));
    for (count, index) in turns.take(4).enumerate() {
        let (peak, y) = rows[index];
        if y.abs() >= 0.98 * height {
            continue;
        }
        let end = rows.partition_point(|&(x, _)| r * (x - peak) < 2.5_f64.ln());
        if end < index + 3 {
            continue;
        }
        let chart = &rows[..end];
        for a in [height, -height] {
            let lift = |lobe: i32, t: f64| {
                let sign = if lobe % 2 == 0 { 1. } else { -1. };
                f64::from(lobe) * PI + (sign * t / a).acos()
            };
            for lobe in 0..5 {
                let b = lift(lobe, y);
                let initial = lift(lobe - count as i32, limit);
                if initial.abs() >= b {
                    continue;
                }
                let d = (initial / b).asin();
                let c = (FRAC_PI_2 - d) * (-r * peak).exp();
                let Some(p) = refine_nested(chart, [a, b, c, r, d]) else { continue };
                if loss(chart, f64::INFINITY, |x| nested_value(p, x)) < height * height * 1e-18
                    && let Some(expr) = polish_nested(trace, rows, direction, p)
                {
                    return Some(expr);
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 32 {
        return None;
    }
    let height = max_abs(y);
    if !height.is_normal() || !y.iter().any(|&v| v < 0.) || !y.iter().any(|&v| v > 0.) {
        return None;
    }
    let unit = (0.95..=1.).contains(&height) && y.iter().map(|v| v * v).sum::<f64>() > 0.3 * y.len() as f64;
    let mut trace = Trace { x, y, scale: median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()), axis: 0 };
    let mut rows = Vec::with_capacity(y.len());
    for axis in 0..x.cols() {
        trace.axis = axis;
        rows.clear();
        rows.extend(x.col_iter(axis).zip(y.iter().copied()));
        rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        if unit && rows.windows(2).filter(|p| p[0].1 * p[1].1 < 0.).count() > y.len() / 12 {
            if let Some(expr) = exponential(&trace, &rows) {
                return Some(expr);
            }
            for log in [false, true] {
                for reciprocal in [false, true] {
                    if let Some(expr) = transformed(&trace, &rows, log, reciprocal) {
                        return Some(expr);
                    }
                }
            }
        }
        if let Some(expr) = nested(&trace, &rows, 1., height) {
            return Some(expr);
        }
        rows.reverse();
        for row in &mut rows {
            row.0 = -row.0;
        }
        if let Some(expr) = nested(&trace, &rows, -1., height) {
            return Some(expr);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(law: fn(&[f64]) -> f64) {
        let mut state = 0x7d2180a5bc6ef341u64;
        let mut sample = |n| {
            Mat::from_fn(n, 3, |_, j| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = (state >> 11) as f64 / (1u64 << 53) as f64;
                match j {
                    0 => 2. * u - 1.,
                    1 => 0.08 + 0.92 * u,
                    _ => 18. * u - 9.,
                }
            })
        };
        let x = sample(384);
        let mut y: Vec<_> = (0..x.rows()).map(|i| law(x.row(i))).collect();
        let found = propose(&x, &y).unwrap();
        let test = sample(73);
        for i in 0..test.rows() {
            let row = test.row(i);
            assert!((found.eval_at(row) - law(row)).abs() < 1e-10, "{found}");
        }
        y[41] = -y[41];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn exposes_an_unknown_rate_under_many_turns() {
        check(|x| (0.82 * (11. + 1.37 * x[0]).exp()).cos());
    }

    #[test]
    fn preserves_denominator_grouping_near_a_logarithmic_pole() {
        check(|x| (-43_057_917.312 / (37. * x[1].ln())).sin());
    }

    #[test]
    fn resolves_the_limit_on_a_reversed_clock() {
        check(|x| -2.3 * (5.29 * (0.91 * (-1.6 * x[2]).exp() - 2.21).sin()).cos());
    }
}
