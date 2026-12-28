use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{all_finite, max_abs, median};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_linalg::inv;

use super::trial::{Effort, Stop, rehearsed};
use super::{solve, spectrum};

mod paired;

const MAX_PLANE: usize = 10;

fn wrap(t: f64) -> f64 {
    t - TAU * (t / TAU).round()
}

fn linear(a: &[f64], x: &[f64]) -> f64 {
    a.iter().zip(x).map(|(b, v)| b * v).sum()
}

struct Section<'a> {
    x: &'a Mat,
    y: &'a [f64],
    h: Mat,
    trend: Vec<f64>,
    height: f64,
    z: Vec<f64>,
    angle: Vec<f64>,
}

impl<'a> Section<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let n = y.len();
        let m = x.cols() + 1;
        let h = Mat::from_fn(n, m, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
        let mut a = Mat::zeros(n, m);
        let mut trend = vec![0.; m];
        let mut z = y.to_vec();
        let mut height = max_abs(y);
        for p in [2, 4, 8, 16, 32, 64, 128, 256] {
            for (i, r) in z.iter_mut().enumerate() {
                let weight = (r.abs() / height).powi(p / 2 - 1);
                for (u, t) in a.row_mut(i).iter_mut().zip(h.row(i)) {
                    *u = t * weight;
                }
                *r *= weight;
            }
            for (b, v) in trend.iter_mut().zip(solve(&mut a, &z)?) {
                *b += v / f64::from(p - 1);
            }
            for i in 0..n {
                z[i] = y[i] - linear(&trend, h.row(i));
            }
            height = max_abs(&z);
            if !height.is_normal() {
                return None;
            }
        }
        for v in &mut z {
            *v /= height;
        }
        if z.iter().map(|t| t * t).sum::<f64>() < 0.08 * n as f64 {
            return None;
        }
        let angle = z.iter().map(|v| v.acos()).collect();
        Some(Self { x, y, h, trend, height, z, angle })
    }
}

#[derive(Clone, Copy)]
struct Clock {
    axis: Option<usize>,
    params: [f64; 4],
}

impl Clock {
    fn eval(self, x: &[f64]) -> (f64, [f64; 4]) {
        let [phase, depth, rate, shift] = self.params;
        let Some(j) = self.axis else { return (phase, [1., 0., 0., 0.]) };
        let (s, c) = (rate * x[j] + shift).sin_cos();
        (phase + depth * s, [1., s, depth * c * x[j], depth * c])
    }
}

struct Line {
    axis: usize,
    rate: f64,
    angle: f64,
    power: f64,
}

impl Section<'_> {
    fn line(&self, rows: &[usize], axis: usize, mean: f64, energy: f64) -> Option<Line> {
        const BINS: usize = 512;
        let n = rows.len() as f64;
        let radius = rows.iter().map(|&i| self.x[(i, axis)].abs()).fold(0., f64::max);
        let step = PI / (6. * radius);
        let trace = spectrum::trace(BINS, rows.iter().map(|&i| (step * self.x[(i, axis)], self.z[i] - mean)));
        let mut best = None;
        let mut bound = (9. / n).max(0.16);
        for k in 5..BINS {
            let (c, s) = trace.bin(k + 1);
            let power = (s * s + c * c) / (n * energy);
            if power > bound {
                best = Some(Line { axis, rate: step * (k + 1) as f64, angle: s.atan2(c), power });
                bound = power;
            }
        }
        best
    }

    fn clocks(&self, rows: &[usize], line: Line) -> Vec<(f64, Clock)> {
        let mut candidates = Vec::new();
        let mut basis = vec![[0.; 4]; rows.len()];
        for h in 1..=4 {
            let rate = line.rate / f64::from(h);
            let mut best = None;
            let mut loss = f64::INFINITY;
            for k in 0..h {
                let shift = (f64::from(h % 2) * FRAC_PI_2 + f64::from(k) * PI - line.angle) / f64::from(h);
                for (&i, pair) in rows.iter().zip(&mut basis) {
                    let (s, c) = (0.5 * (rate * self.x[(i, line.axis)] + shift).sin()).sin_cos();
                    *pair = [0., 1., s, c];
                }
                for level in 1..=13 {
                    let depth = 0.5 * f64::from(level);
                    let (mut ss, mut cc, mut sc, mut sy, mut cy) = (0., 0., 0., 0., 0.);
                    for (&i, pair) in rows.iter().zip(&mut basis) {
                        let [a, b, u, v] = *pair;
                        let (s, c) = (a * v + b * u, b * v - a * u);
                        pair[0] = s;
                        pair[1] = c;
                        ss += s * s;
                        cc += c * c;
                        sc += s * c;
                        sy += s * self.z[i];
                        cy += c * self.z[i];
                    }
                    let phase = (sc * cy - cc * sy).atan2(ss * cy - sc * sy);
                    let (s, c) = phase.sin_cos();
                    let cost = basis.iter().zip(rows).map(|([u, v, ..], &i)| ((c * v - s * u - self.z[i]) / 0.3).powi(2).ln_1p()).sum();
                    if cost < loss {
                        loss = cost;
                        best = Some(Clock { axis: Some(line.axis), params: [phase, depth, rate, shift] });
                    }
                }
            }
            if let Some(clock) = best {
                candidates.push((loss, clock));
            }
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        candidates
    }

    fn tune(&self, rows: &[usize], mut clock: Clock) -> Option<Clock> {
        let mut a = Mat::zeros(rows.len(), 4);
        let mut residual = vec![0.; rows.len()];
        for _ in 0..8 {
            for (r, &i) in rows.iter().enumerate() {
                let (t, grad) = clock.eval(self.x.row(i));
                let (s, c) = t.sin_cos();
                let err = c - self.z[i];
                let w = 1. / (1. + (err / 0.25).powi(2)).sqrt();
                residual[r] = w * err;
                for (v, g) in a.row_mut(r).iter_mut().zip(grad) {
                    *v = w * s * g;
                }
            }
            for (p, step) in clock.params.iter_mut().zip(solve(&mut a, &residual)?) {
                *p += step;
            }
        }
        Some(clock)
    }

    fn plane(&self, num: usize, supports: &[usize], clock: Clock) -> Option<Vec<f64>> {
        let m = self.h.cols();
        let n = self.y.len();
        let angles: Vec<_> = (0..n)
            .map(|i| {
                let offset = clock.eval(self.x.row(i)).0;
                [wrap(self.angle[i] - offset), wrap(-self.angle[i] - offset)]
            })
            .collect();
        const VOTES: usize = 96;
        let rows: [usize; VOTES] = std::array::from_fn(|k| k * n / VOTES);
        let u = rows.map(|i| self.x[(i, num)]);
        let sheets = [0, 1].map(|s| rows.map(|i| angles[i][s]));
        let features: Vec<_> = (0..m).map(|j| rows.map(|i| self.h[(i, j)])).collect();
        let mut best = None;
        let mut bound = 0.35 * VOTES as f64;
        for idx in supports.chunks_exact(m).take(1 << (MAX_PLANE - m)) {
            let Ok(inverse) = inv(&Mat::from_fn(m, m, |i, j| self.h[(idx[i], j)])) else { continue };
            for mask in 0..1usize << m {
                let mut rhs = [0.; MAX_PLANE];
                for (j, &i) in idx.iter().enumerate() {
                    rhs[j] = self.x[(i, num)] / angles[i][(mask >> j) & 1];
                }
                if !all_finite(&rhs[..m]) {
                    continue;
                }
                let mut den = [0.; MAX_PLANE];
                for (j, d) in den[..m].iter_mut().enumerate() {
                    *d = linear(inverse.row(j), &rhs[..m]);
                }
                let mut d = [0.; VOTES];
                for (c, column) in den.iter().zip(&features) {
                    for (d, h) in d.iter_mut().zip(column) {
                        *d += c * h;
                    }
                }
                let votes: [f64; VOTES] = std::array::from_fn(|k| {
                    let q = u[k] / d[k];
                    let delta = wrap(q - sheets[0][k]).abs().min(wrap(q - sheets[1][k]).abs());
                    1. / (1. + (delta / 0.18).powi(2))
                });
                let score = votes.iter().sum::<f64>();
                if score > bound {
                    bound = score;
                    best = Some(den);
                }
            }
        }
        best.map(|p| p[..m].to_vec())
    }

    fn recover(&self, num: usize, supports: &[usize], clock: Clock) -> Option<Expr> {
        self.refine(num, self.plane(num, supports, clock)?, clock, self.trend.clone())
    }

    fn refine(&self, num: usize, den: Vec<f64>, clock: Clock, trend: Vec<f64>) -> Option<Expr> {
        rehearsed(|effort| self.solve(num, den.clone(), clock, trend.clone(), effort))
    }

    fn solve(&self, num: usize, mut den: Vec<f64>, mut clock: Clock, mut trend: Vec<f64>, effort: Effort) -> Result<Expr, Stop> {
        let mut height = self.height;
        let n = self.y.len();
        let m = trend.len();
        let active = if clock.axis.is_some() { 4 } else { 1 };
        let mut a = Mat::zeros(n, 2 * m + 1 + active);
        let mut residual = vec![0.; n];
        for iteration in 0..=16 {
            let mut worst = 0f64;
            for (i, r) in residual.iter_mut().enumerate() {
                let h = self.h.row(i);
                let d = linear(&den, h);
                let u = self.x[(i, num)];
                let (offset, grad) = clock.eval(self.x.row(i));
                let (s, c) = (offset + u / d).sin_cos();
                let err = self.y[i] - linear(&trend, h) - height * c;
                worst = worst.max(err.abs());
                let robust = 1. / (1. + (err / (0.35 * self.height)).powi(2)).sqrt();
                let weight = d * d * robust;
                *r = weight * err;
                let row = a.row_mut(i);
                for j in 0..m {
                    row[j] = h[j] * weight;
                    row[m + 1 + active + j] = h[j] * u * height * s * robust;
                }
                row[m] = c * weight;
                for j in 0..active {
                    row[m + 1 + j] = -height * s * grad[j] * weight;
                }
            }
            if effort == Effort::Trial && worst < 1e-4 * self.height {
                return Err(Stop::Unsure);
            }
            if iteration == 16 && worst > 1e-5 * self.height {
                return Err(Stop::Reject);
            }
            if iteration == 16 || worst < 2e-14 * self.height {
                break;
            }
            let step = effort.solve(&mut a, &residual)?;
            for (b, v) in trend.iter_mut().zip(&step) {
                *b += v;
            }
            height += step[m];
            for (p, v) in clock.params.iter_mut().zip(&step[m + 1..m + 1 + active]) {
                *p += v;
            }
            for (d, v) in den.iter_mut().zip(&step[m + 1 + active..]) {
                *d += v;
            }
        }
        if !all_finite(&den) || !height.is_normal() || !all_finite(&trend) || !all_finite(&clock.params) {
            return Err(Stop::Reject);
        }
        self.write(num, &den, clock, &trend, height).ok_or(Stop::Reject)
    }

    fn write(&self, num: usize, den: &[f64], clock: Clock, trend: &[f64], height: f64) -> Option<Expr> {
        let scale = *den.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        if !scale.is_normal() {
            return None;
        }
        let [phase, depth, rate, shift] = clock.params;
        let mut arg = Expr::float(1. / scale) * Expr::sym(num) / affine(den, scale, &self.h, scale.abs());
        if let Some(axis) = clock.axis {
            arg = arg + wave(Expr::float(rate) * Expr::sym(axis), shift - FRAC_PI_2, depth);
        }
        let law = affine(trend, 1., &self.h, self.height) + wave(arg, phase, height);
        let pred = predict(&law, &Columns::new(self.x))?;
        (fvu(&pred, self.y)? < 1e-17 && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 2e-8 * self.height)).then_some(law)
    }

    fn small_arc(&self, num: usize) -> Option<Expr> {
        let (n, m) = self.h.shape();
        let u = self.x.col(num);
        let floor = 0.02 * median(&u.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if !(floor > 0.) {
            return None;
        }
        let mut trend = self.trend.clone();
        let mut r = vec![0.; n];
        let mut a = Mat::zeros(n, m);
        let mut scale = vec![0.; n];
        for _ in 0..10 {
            for i in 0..n {
                r[i] = self.y[i] - linear(&trend, self.h.row(i));
                scale[i] = r[i].abs() / u[i].abs().max(floor);
            }
            let size = median(&scale);
            for i in 0..n {
                let w = (size * u[i].abs().max(floor)).hypot(r[i]).recip();
                for (p, v) in a.row_mut(i).iter_mut().zip(self.h.row(i)) {
                    *p = w * v;
                }
                r[i] *= w;
            }
            for (b, t) in trend.iter_mut().zip(solve(&mut a, &r)?) {
                *b += t;
            }
        }
        for (i, t) in scale.iter_mut().enumerate() {
            *t = ((self.y[i] - linear(&trend, self.h.row(i))) / self.height).clamp(-1., 1.).asin();
        }
        let mut plane = vec![0.; m];
        for iter in 0..15 {
            let mut inliers = 0;
            for i in 0..n {
                let div = u[i].abs().max(floor);
                let err = (u[i] - scale[i] * linear(&plane, self.h.row(i))) / div;
                inliers += usize::from(err.abs() < 0.45);
                let w = if iter == 0 { 1. } else { err.hypot(0.2).recip() };
                r[i] = w * err;
                for (p, v) in a.row_mut(i).iter_mut().zip(self.h.row(i)) {
                    *p = w * scale[i] * v / div;
                }
            }
            if iter == 4 && inliers * 4 < n {
                return None;
            }
            for (b, t) in plane.iter_mut().zip(solve(&mut a, &r)?) {
                *b += t;
            }
        }
        self.refine(num, plane, Clock { axis: None, params: [-FRAC_PI_2, 0., 0., 0.] }, trend)
    }
}

fn affine(coeffs: &[f64], scale: f64, h: &Mat, unit: f64) -> Expr {
    let mut out = Expr::zero();
    for (j, &v) in coeffs.iter().enumerate() {
        if (0..h.rows()).all(|i| (v * h[(i, j)]).abs() <= 1e-13 * unit) {
            continue;
        }
        let b = v / scale;
        let c = if b == 1. { Expr::one() } else { Expr::float(b) };
        out = out + if j == 0 { c } else { c * Expr::sym(j - 1) };
    }
    out
}

fn wave(arg: Expr, phase: f64, gain: f64) -> Expr {
    let t = wrap(phase);
    let quarter = (t / FRAC_PI_2).round();
    if (t - quarter * FRAC_PI_2).abs() > 1e-13 {
        return Expr::float(gain) * (arg + Expr::float(t)).cos();
    }
    match quarter as i32 {
        0 => Expr::float(gain) * arg.cos(),
        1 => Expr::float(-gain) * arg.sin(),
        -1 => Expr::float(gain) * arg.sin(),
        _ => Expr::float(-gain) * arg.cos(),
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..MAX_PLANE).contains(&x.cols()) || x.rows() != y.len() || y.len() < 160 {
        return None;
    }
    let section = Section::new(x, y)?;
    let mut order: Vec<_> = (0..y.len()).collect();
    for num in 0..x.cols() {
        order.sort_unstable_by(|&i, &j| x[(i, num)].abs().total_cmp(&x[(j, num)].abs()));
        let (rows, supports) = order.split_at((y.len() / 8).max(40));
        let mut angles: Vec<_> = rows.iter().map(|&i| section.angle[i]).collect();
        let middle = median(&angles);
        for t in &mut angles {
            *t = (*t - middle).abs();
        }
        let deviation = median(&angles);
        if deviation < 0.25 {
            let clock = Clock { axis: None, params: [middle, 0., 0., 0.] };
            if let Some(law) = section.recover(num, supports, clock) {
                return Some(law);
            }
        }
        let n = rows.len() as f64;
        let mean = rows.iter().map(|&i| section.z[i]).sum::<f64>() / n;
        let energy = rows.iter().map(|&i| (section.z[i] - mean).powi(2)).sum::<f64>();
        if energy < 0.01 * n {
            continue;
        }
        let line = (0..x.cols()).filter(|&j| j != num).filter_map(|j| section.line(rows, j, mean, energy)).max_by(|a, b| a.power.total_cmp(&b.power));
        if let Some(line) = line {
            for (_, clock) in section.clocks(rows, line).into_iter().take(2) {
                if let Some(clock) = section.tune(rows, clock)
                    && let Some(law) = section.recover(num, supports, clock)
                {
                    return Some(law);
                }
            }
        }
    }
    if median(&section.z.iter().map(|v| v.abs()).collect::<Vec<_>>()) < 0.55
        && let Some(law) = (0..x.cols()).find_map(|j| section.small_arc(j))
    {
        return Some(law);
    }
    section.paired()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(f: fn(&[f64]) -> f64) -> (Mat, Vec<f64>) {
        let mut state = 0x45679193abf49461u64;
        let x = Mat::from_fn(384, 3, |_, _| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.
        });
        let y = (0..x.rows()).map(|i| f(x.row(i))).collect();
        (x, y)
    }

    fn tilted(x: &[f64]) -> f64 {
        let (u, v, w) = (x[0], x[1], x[2]);
        let d = 1. - 0.26 * u + 2.1 * v + 0.37 * w;
        1.04 - 1.6 * v + 1.3 * w + 1.94 * (0.27 + 1.9 * u / d).cos()
    }

    #[test]
    fn extrapolates_both_sides_of_a_tilted_pole() {
        let (x, y) = sample(tilted);
        let law = propose(&x, &y).unwrap();
        for d in [-2., -0.001, 0.001, 3.] {
            let (u, w) = (1.7, -2.2);
            let v = (d - 1. + 0.26 * u - 0.37 * w) / 2.1;
            let point = [u, v, w];
            assert!((law.eval_at(&point) - tilted(&point)).abs() < 1e-8);
        }
    }

    #[test]
    fn recovers_modulation_with_free_shifts_and_drift() {
        fn modulated(x: &[f64]) -> f64 {
            let (u, v, w) = (x[0], x[1], x[2]);
            let d = 0.61 + 0.14 * u - 0.7 * v + 1.1 * w;
            1.3 + 0.53 * u - 0.61 * w + 1.7 * (0.14 + 0.8 * v / d + 2.07 * (7.7 * u - 0.41).sin()).cos()
        }
        let (x, y) = sample(modulated);
        let law = propose(&x, &y).unwrap();
        for point in [[2.3, -1.2, 0.5], [-2.7, 0.3, 1.9], [0.2, 0., -3.1]] {
            assert!((law.eval_at(&point) - modulated(&point)).abs() < 1e-10);
        }
    }

    #[test]
    fn nearby_modulation_coordinates_resolve_a_weak_inner_wave() {
        let law = |x: &[f64]| 1.7 * (1.22 * x[1] / x[2] + 0.72 * (1.136 * x[0] - 0.29).sin() + 0.2).cos();
        let (x, y) = sample(law);
        let found = Section::new(&x, &y).unwrap().paired().unwrap();
        for row in [[-2.1, 3.8, 0.07], [1.3, 1.3, -1.7], [9.1, 4.2, -0.01]] {
            assert!((found.eval_at(&row) - law(&row)).abs() < 1e-8, "{found}");
        }
    }

    #[test]
    fn a_bad_sign_at_the_pole_still_vetoes_the_fit() {
        let (x, mut y) = sample(tilted);
        let gap = |i| (1. - 0.26 * x[(i, 0)] + 2.1 * x[(i, 1)] + 0.37 * x[(i, 2)]).abs();
        let i = (0..x.rows()).min_by(|&a, &b| gap(a).total_cmp(&gap(b))).unwrap();
        let drift = 1.04 - 1.6 * x[(i, 1)] + 1.3 * x[(i, 2)];
        y[i] = 2. * drift - y[i];
        assert!(propose(&x, &y).is_none());
    }
}
