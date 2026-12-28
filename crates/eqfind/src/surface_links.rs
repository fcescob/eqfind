use std::f64::consts::{FRAC_PI_2, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{allclose, lstsq_gelsy, lstsq_gelsy_mat, max_abs, median};
use eqfind_core::{Columns, Expr, Mat};

#[derive(Clone, Copy)]
enum Coordinate {
    Axis(usize),
    Sum,
    Difference,
    Product,
}

impl Coordinate {
    fn value(self, r: &[f64]) -> f64 {
        match self {
            Self::Axis(i) => r[i],
            Self::Sum => r[0] + r[1],
            Self::Difference => r[0] - r[1],
            Self::Product => r[0] * r[1],
        }
    }

    fn expr(self) -> Expr {
        match self {
            Self::Axis(i) => Expr::sym(i),
            Self::Sum => Expr::sym(0) + Expr::sym(1),
            Self::Difference => Expr::sym(0) - Expr::sym(1),
            Self::Product => Expr::sym(0) * Expr::sym(1),
        }
    }
}

#[derive(Clone, Copy)]
enum Envelope {
    Linear,
    Square,
    Log,
}

impl Envelope {
    fn value(self, t: f64) -> f64 {
        match self {
            Self::Linear => t,
            Self::Square => t * t,
            Self::Log => t.abs().ln(),
        }
    }

    fn expr(self, t: &Expr, negative: bool) -> Expr {
        match self {
            Self::Linear => t.clone(),
            Self::Square => t.powi(2),
            Self::Log if negative => (-t).log(),
            Self::Log => t.log(),
        }
    }
}

const EXTRA: [f64; 3] = [0., 0.02, 0.25];
const LIFTS: usize = EXTRA.len() * EXTRA.len();

fn lifts(data: &[(f64, f64)], sample: &[usize]) -> Option<Mat> {
    let (mut lo, mut hi) = (data[0].1, data[0].1);
    let mut turns = Vec::new();
    for (i, w) in data.windows(3).enumerate() {
        let [(a, u), (b, v), (c, y)] = [w[0], w[1], w[2]];
        if a == b || b == c {
            return None;
        }
        if (u < v && y <= v) || (u > v && y >= v) {
            if turns.len() >= (data.len() / 6).min(32) {
                return None;
            }
            let left = (v - u) / (b - a);
            let q = ((y - v) / (c - b) - left) / (c - a);
            let slope = left + q * (b - a);
            let height = v - slope * slope / (4. * q);
            turns.push((i + 1 + usize::from(slope / q < 0.), height, v, u > v));
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if turns.is_empty() {
        return None;
    }
    lo = lo.min(data.last()?.1);
    hi = hi.max(data.last()?.1);
    let span = hi - lo;
    if !(span > 0. && span.is_finite()) {
        return None;
    }
    let tol = 0.0025 * span;
    for &(_, h, _, _) in &turns {
        if (h - lo).abs() <= tol {
            lo = lo.min(h);
        }
        if (h - hi).abs() <= tol {
            hi = hi.max(h);
        }
    }
    let mut phases = Mat::zeros(sample.len(), LIFTS);
    for k in 0..LIFTS {
        let min = lo - EXTRA[k % EXTRA.len()] * span;
        let max = hi + EXTRA[k / EXTRA.len()] * span;
        let (mut sign, mut origin, mut j) = (1., 0., 0);
        for (i, &row) in sample.iter().enumerate() {
            while j < turns.len() && turns[j].0 <= row {
                let (_, height, v, valley) = turns[j];
                let uncertainty = tol + (height - v).abs();
                if valley && min == lo && height - lo <= uncertainty {
                    origin += sign * TAU;
                    sign = -sign;
                } else if !valley && max == hi && hi - height <= uncertainty {
                    sign = -sign;
                }
                j += 1;
            }
            let c = 1. - 2. * (max - data[row].1) / (max - min);
            phases[(i, k)] = origin + sign * c.clamp(-1., 1.).acos();
        }
    }
    Some(phases)
}

const SPACES: [&[usize]; 3] = [&[0, 1, 2, 3], &[0, 1, 2, 4, 5], &[0, 1, 2, 3, 4, 5]];

struct Point {
    t: f64,
    z: f64,
    y: f64,
}

impl Point {
    fn row(&self, rate: f64) -> [f64; 6] {
        let (s, c) = (self.t * rate).sin_cos();
        [1., s, c, self.z, self.z * s, self.z * c]
    }
}

#[derive(Clone, Copy)]
struct Phase {
    rate: f64,
    beta: [f64; 6],
}

fn seeds(points: &[Point], sample: &[usize], lifts: &Mat, space: &[usize]) -> impl Iterator<Item = Phase> {
    let mut m = Mat::zeros(sample.len(), space.len());
    let mut best = [(f64::INFINITY, Phase { rate: 0., beta: [0.; 6] }); LIFTS];
    for bin in 1..=40 {
        let rate = bin as f64 * FRAC_PI_2 / 2.;
        for (i, &index) in sample.iter().enumerate() {
            let row = points[index].row(rate);
            for (j, &k) in space.iter().enumerate() {
                m[(i, j)] = row[k];
            }
        }
        let Ok(fit) = lstsq_gelsy_mat(&m, lifts, Some(1e-10)) else { continue };
        if fit.rank != space.len() {
            continue;
        }
        for (k, seed) in best.iter_mut().enumerate() {
            let mut error = 0.;
            for (i, row) in m.row_iter().enumerate() {
                let pred = row.iter().enumerate().map(|(j, &t)| t * fit.x[(j, k)]).sum::<f64>();
                error += (pred - lifts[(i, k)]).powi(2);
                if error >= seed.0 {
                    break;
                }
            }
            if error < seed.0 {
                let mut beta = [0.; 6];
                for (j, &index) in space.iter().enumerate() {
                    beta[index] = fit.x[(j, k)];
                }
                *seed = (error, Phase { rate, beta });
            }
        }
    }
    best.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let cutoff = 0.04 * sample.len() as f64;
    best.into_iter().take_while(move |(e, _)| *e < cutoff).map(|(_, p)| p)
}

struct Solve<'a> {
    points: &'a [Point],
    space: &'a [usize],
    jac: Mat,
    residual: Vec<f64>,
}

impl Solve<'_> {
    fn evaluate(&mut self, phase: Phase) -> (f64, f64, f64) {
        let (mut mean, mut cross) = (0., 0.);
        for (i, p) in self.points.iter().enumerate() {
            let r = p.row(phase.rate);
            let angle = r.iter().zip(phase.beta).map(|(t, b)| t * b).sum::<f64>();
            let (s, c) = angle.sin_cos();
            mean += c;
            cross += c * p.y;
            let [_, a, b, _, d, e] = phase.beta;
            let j = self.jac.row_mut(i);
            j[0] = 1.;
            j[1] = c;
            j[2] = -s * p.t * ((a + d * p.z) * r[2] - (b + e * p.z) * r[1]);
            for (l, &k) in self.space.iter().enumerate() {
                j[3 + l] = -s * r[k];
            }
        }
        mean /= self.points.len() as f64;
        let variance = self.jac.row_iter().map(|r| (r[1] - mean).powi(2)).sum::<f64>();
        let gain = cross / variance;
        let mut loss = 0.;
        for ((r, p), err) in self.jac.row_iter().zip(self.points).zip(&mut self.residual) {
            *err = p.y - gain * (r[1] - mean);
            loss += *err * *err;
        }
        (loss, -gain * mean, gain)
    }

    fn refine(&mut self, mut phase: Phase, spread: f64) -> Option<(Phase, f64, f64)> {
        let mut fit = self.evaluate(phase);
        for _ in 0..18 {
            let (loss, bias, gain) = fit;
            if loss <= spread * 1e-27 {
                return Some((phase, bias, gain));
            }
            if !(loss < spread * 0.1) || gain == 0. {
                return None;
            }
            let step = lstsq_gelsy(&self.jac, &self.residual, Some(1e-12)).ok()?;
            if step.rank < self.jac.cols() {
                return None;
            }
            let mut scale = 1. / gain;
            let mut next = phase;
            for _ in 0..7 {
                next.rate = phase.rate + scale * step.x[2];
                for (j, &k) in self.space.iter().enumerate() {
                    next.beta[k] = phase.beta[k] + scale * step.x[3 + j];
                }
                fit = self.evaluate(next);
                if fit.0 < loss {
                    break;
                }
                scale *= 0.5;
            }
            if fit.0 >= loss {
                return None;
            }
            phase = next;
        }
        None
    }
}

impl Phase {
    fn decode(self, t: Expr, z: Expr, span: f64, scale: f64, bias: f64, gain: f64) -> Expr {
        let [offset, s, c, trend, u, v] = self.beta;
        let arg = Expr::float(self.rate / span) * t;
        let affine = |a: f64, b: f64| {
            if b.abs() <= 1e-13 { Expr::float(a) } else { Expr::float(a) + Expr::float(b / scale) * &z }
        };
        let angle = if s.hypot(c) >= u.hypot(v) { c.atan2(s) } else { v.atan2(u) };
        let (p, q) = angle.sin_cos();
        let wave = if (s * p - c * q).abs().max((u * p - v * q).abs()) < 1e-12 {
            let carrier = if angle.abs() < 1e-13 { arg.sin() } else { (arg + Expr::float(angle)).sin() };
            affine(s * q + c * p, u * q + v * p) * carrier
        } else {
            affine(s, u) * arg.sin() + affine(c, v) * arg.cos()
        };
        let turn = (offset / FRAC_PI_2).round();
        let shift = offset - turn * FRAC_PI_2;
        let phase = if shift.abs() < 1e-13 && trend.abs() < 1e-13 { wave } else { affine(shift, trend) + wave };
        let (value, sign) = match (turn as i64).rem_euclid(4) {
            0 => (phase.cos(), 1.),
            1 => (phase.sin(), -1.),
            2 => (phase.cos(), -1.),
            _ => (phase.sin(), 1.),
        };
        Expr::float(bias) + Expr::float(sign * gain) * value
    }
}

fn search(x: &Mat, y: &[f64], axis: Coordinate) -> Option<Expr> {
    let mut data: Vec<_> = x.row_iter().zip(y).map(|(r, &v)| (axis.value(r), v)).collect();
    data.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    data.dedup();
    let n = data.len();
    if n < 48 {
        return None;
    }
    let (a, b) = (data[0].0, data[n - 1].0);
    let span = b - a;
    if !(span > 0. && span.is_finite()) {
        return None;
    }
    let m = n.min(96);
    let sample: Vec<_> = (0..m).map(|i| i * (n - 1) / (m - 1)).collect();
    let phases = lifts(&data, &sample)?;
    let origin = data[0].1;
    let center = data.iter().map(|&(_, v)| v - origin).sum::<f64>() / n as f64;
    let mut points: Vec<_> = data.iter().map(|&(t, v)| Point { t: t / span, z: 0., y: (v - origin) - center }).collect();
    let spread = points.iter().map(|p| p.y * p.y).sum::<f64>();
    for env in [Envelope::Linear, Envelope::Log, Envelope::Square] {
        if matches!(env, Envelope::Log) && a <= 0. && b >= 0. {
            continue;
        }
        let scale = max_abs(&[env.value(a), env.value(b)]);
        if !scale.is_finite() || scale == 0. {
            continue;
        }
        for (p, &(t, _)) in points.iter_mut().zip(&data) {
            p.z = env.value(t) / scale;
        }
        for space in SPACES {
            let mut candidates = seeds(&points, &sample, &phases, space).peekable();
            if candidates.peek().is_none() {
                continue;
            }
            let mut solver = Solve { points: &points, space, jac: Mat::zeros(n, 3 + space.len()), residual: vec![0.; n] };
            for seed in candidates {
                let Some((phase, bias, gain)) = solver.refine(seed, spread) else { continue };
                let t = axis.expr();
                let z = env.expr(&t, b < 0.);
                let law = phase.decode(t, z, span, scale, origin + (center + bias), gain);
                let Some(pred) = predict(&law, &Columns::new(x)) else { continue };
                let floor = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>()).min(1.);
                if allclose(&pred, y, 1e-10, 1e-12 * floor) && fvu(&pred, y).is_some_and(|e| e <= 1e-22) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=2).contains(&x.cols()) || y.len() < 48 {
        return None;
    }
    let pairs = [Coordinate::Sum, Coordinate::Difference, Coordinate::Product];
    let axes = (0..x.cols()).map(Coordinate::Axis);
    axes.chain(pairs.into_iter().filter(|_| x.cols() == 2)).find_map(|axis| search(x, y, axis))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;
    use eqfind_npyrand::Generator;

    fn exercise(x: &Mat, outside: &Mat, law: impl Fn(&[f64]) -> f64) {
        let y: Vec<_> = x.row_iter().map(&law).collect();
        let expected: Vec<_> = outside.row_iter().map(law).collect();
        let found = propose(x, &y).expect("a simple phase should survive its folds");
        for (input, target) in [(x, y), (outside, expected)] {
            let pred = values(&found, input);
            assert!(fvu(&pred, &target).unwrap() < 1e-22, "{found}");
            assert!(allclose(&pred, &target, 1e-10, 1e-12), "{found}");
        }
    }

    #[test]
    fn drift_and_phase_modulation_ignore_the_unused_axis() {
        let mut rng = Generator::new(2801);
        let x = Mat::from_vec(220, 2, rng.uniform_vec(-2.6, 2.6, 440));
        let outer = Mat::from_vec(84, 2, rng.uniform_vec(2.7, 5.4, 168));
        for j in [1, 0] {
            let b = rng.uniform_vec(-0.4, 0.4, 7);
            exercise(&x, &outer, |r| {
                let t = r[j];
                let h = (2.5 + b[0]) * t + (0.9 + b[1]) * ((1.2 + b[2]) * t + b[3]).sin();
                b[4] - (1. + b[5]) * (h + b[6]).cos()
            });
        }
    }

    #[test]
    fn a_logarithmic_envelope_can_reverse_before_the_next_fold() {
        let mut rng = Generator::new(8052);
        let x = Mat::from_vec(320, 2, rng.uniform_vec(0.01, 3.4, 640));
        let outer = Mat::from_vec(84, 2, rng.uniform_vec(3.5, 6., 168));
        let b = rng.uniform_vec(-0.2, 0.2, 6);
        exercise(&x, &outer, |r| {
            let t = r[0];
            let envelope = (1.2 + b[0]) * t.ln() + b[1];
            b[2] + (1. + b[3]) * (envelope * ((1.3 + b[4]) * t + b[5]).cos()).sin()
        });
    }

    #[test]
    fn independent_quadratures_on_a_two_input_projection() {
        let mut rng = Generator::new(4465);
        let x = Mat::from_vec(320, 2, rng.uniform_vec(-2., 2., 640));
        let mut extrapolated = rng.uniform_vec(2.2, 3.6, 160);
        for v in extrapolated.iter_mut().skip(1).step_by(2) {
            *v = -*v;
        }
        let outer = Mat::from_vec(80, 2, extrapolated);
        let b = rng.uniform_vec(-0.15, 0.15, 7);
        exercise(&x, &outer, |r| {
            let t = r[1] - r[0];
            let (s, c) = ((1.5 + b[0]) * t).sin_cos();
            let phase = (2.2 + b[1]) * t + (0.6 + b[2] * t) * s + (b[3] + 0.19 * t) * c;
            b[4] + (0.7 + b[5]) * (phase + b[6]).cos()
        });
    }

    #[test]
    fn reject_a_smooth_near_match_with_an_independent_perturbation() {
        let x = Mat::from_vec(144, 2, Generator::new(350).uniform_vec(-2., 2., 288));
        let y: Vec<_> = x.row_iter().map(|r| (2.7 * r[1] + (1.7 * r[1]).sin()).cos() + 1e-7 * r[0]).collect();
        assert!(propose(&x, &y).is_none());
    }
}
