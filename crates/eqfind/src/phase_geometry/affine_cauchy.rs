use std::f64::consts::{FRAC_PI_2, PI};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, max_abs, median, ptp};
use eqfind_core::{Columns, Expr, Mat};

mod denominator;
mod mixture;
mod rational;
mod sections;

use super::spectrum::{Lanes, fused, groups, sin_cos, strongest, total};
use super::trial::{Effort, Normal, Stop, rehearsed};

type Phasor = (f64, f64);

fn phasor(z: f64) -> Phasor {
    let k = 2. / (1. + z * z);
    (k - 1., k * z)
}

#[derive(Clone)]
struct Trend {
    beta: Vec<f64>,
    gain: f64,
}

impl Trend {
    fn at(&self, x: &[f64]) -> f64 {
        self.beta[x.len()] + dot(x, &self.beta[..x.len()])
    }

    fn locate(x: &Mat, y: &[f64]) -> Option<(Self, Vec<f64>)> {
        let (n, d) = x.shape();
        let mut trend = Self { beta: vec![0.; d + 1], gain: 0. };
        let mut a = Mat::zeros(n, d + 1);
        let mut rhs = vec![0.; n];
        let mut residual = y.to_vec();
        for iter in 0..=8 {
            for (p, e) in rhs.iter_mut().zip(&residual) {
                *p = e.abs();
            }
            trend.gain = *rhs.select_nth_unstable_by(n / 2, f64::total_cmp).1;
            if !(trend.gain > 0. && trend.gain.is_finite()) {
                return None;
            }
            if iter == 8 {
                break;
            }
            for (i, &e) in residual.iter().enumerate() {
                let w = (1. + (e / trend.gain).powi(2)).sqrt().recip();
                let row = a.row_mut(i);
                for (p, v) in row.iter_mut().zip(x.row(i)) {
                    *p = w * v;
                }
                row[d] = w;
                rhs[i] = w * e;
            }
            let step = match Normal::new(&a) {
                Ok(normal) => normal.fit(&a, &rhs),
                Err(_) => lstsq_gelsy(&a, &rhs, Some(1e-13)).ok()?.x,
            };
            axpy(1., &step, &mut trend.beta);
            for (i, e) in residual.iter_mut().enumerate() {
                *e = y[i] - trend.at(x.row(i));
            }
        }
        Some((trend, residual))
    }

    fn estimate(x: &Mat, y: &[f64]) -> Option<(Self, Vec<Phasor>)> {
        let (trend, residual) = Self::locate(x, y)?;
        let phase = trend.phase(&residual)?;
        Some((trend, phase))
    }

    fn phase(&self, residual: &[f64]) -> Option<Vec<Phasor>> {
        let n = residual.len();
        let tails = residual.iter().filter(|e| e.abs() > 6. * self.gain).count();
        if tails * 32 < n || tails * 4 > n {
            return None;
        }
        let mut phase = Vec::with_capacity(n);
        let (mut re, mut im) = (0., 0.);
        for e in residual {
            let (c, s) = phasor(e / self.gain);
            phase.push((c, s));
            re += c * c - s * s;
            im += 2. * c * s;
        }
        (re * re + im * im < 16. * n as f64).then_some(phase)
    }
}

struct Axis {
    i: usize,
    j: Option<usize>,
    power: i32,
    v: Vec<f64>,
    step: f64,
}

impl Axis {
    fn bank(x: &Mat) -> Vec<Self> {
        let mut bank = Vec::new();
        for i in 0..x.cols() {
            for j in std::iter::once(None).chain((0..=i).map(Some)) {
                let v: Vec<_> = x.row_iter().map(|r| j.map_or(r[i], |k| r[i] * r[k])).collect();
                let span = ptp(&v);
                if span > 0. && span.is_finite() {
                    bank.push(Self { i, j, power: 1, v, step: FRAC_PI_2 / span });
                }
            }
        }
        bank
    }

    fn expr(&self) -> Expr {
        let x = Expr::sym(self.i);
        if let Some(j) = self.j { x * Expr::sym(j).powi(i64::from(self.power)) } else { x }
    }
}

pub(super) fn background(x: &Mat, y: &[f64]) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let (trend, residual) = Trend::locate(x, y)?;
    Some((trend.beta, trend.gain, residual))
}

struct Pair {
    i: usize,
    j: usize,
    re: f64,
    im: f64,
}

fn conditional_peak(pairs: &[Pair], u: &Axis) -> (f64, f64) {
    const BINS: usize = 192;
    let mut scores = [[0.; 2]; BINS + 1];
    let rows = pairs.iter().map(|&Pair { i, j, re, im }| [2. * u.step * (u.v[i] - u.v[j]), re, im]);
    groups(rows, |[angle, re, im]| {
        let (s, c) = sin_cos(angle);
        let next = |a: &Lanes, b: &Lanes| -> Lanes { std::array::from_fn(|k| fused(2. * c[k], a[k], -b[k])) };
        let (mut l, mut r) = (*re, *re);
        let mut a: Lanes = std::array::from_fn(|k| re[k] * c[k] + im[k] * s[k]);
        let mut b: Lanes = std::array::from_fn(|k| re[k] * c[k] - im[k] * s[k]);
        for score in &mut scores {
            score[0] += total(&l);
            score[1] += total(&r);
            (a, l) = (l, next(&l, &a));
            (b, r) = (r, next(&r, &b));
        }
    });
    let mut best = (0., 0.);
    for (k, &[left, right]) in scores.iter().enumerate() {
        if left > best.0 {
            best = (left, -(k as f64) * u.step);
        }
        if right > best.0 {
            best = (right, k as f64 * u.step);
        }
    }
    (best.0 / pairs.len() as f64, best.1)
}

struct Seed {
    fast: usize,
    slow: usize,
    rate: f64,
    score: f64,
}

fn candidates(bank: &[Axis], phase: &[Phasor], m: usize, threshold: f64) -> Vec<Seed> {
    let n = phase.len();
    let mut order: Vec<_> = (0..n).collect();
    let mut edges = Vec::with_capacity(n - 1);
    let mut pairs = Vec::with_capacity(m);
    let mut seeds = Vec::new();
    for (fast, t) in bank.iter().enumerate() {
        order.sort_unstable_by(|&a, &b| t.v[a].total_cmp(&t.v[b]));
        edges.clear();
        edges.extend(order.windows(2).map(|w| (t.v[w[1]] - t.v[w[0]], w[1], w[0])));
        edges.select_nth_unstable_by(m, |a, b| a.0.total_cmp(&b.0));
        pairs.clear();
        for &(_, i, j) in &edges[..m] {
            let (a, b) = phase[i];
            let (c, d) = phase[j];
            pairs.push(Pair { i, j, re: a * c + b * d, im: b * c - a * d });
        }
        for (slow, u) in bank.iter().enumerate() {
            if fast != slow {
                let (score, rate) = conditional_peak(&pairs, u);
                if score > threshold {
                    seeds.push(Seed { fast, slow, rate, score });
                }
            }
        }
    }
    seeds.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    seeds
}

fn other_peak<const BINS: usize>(phase: &[Phasor], t: &Axis, u: &Axis, rate: f64) -> Option<(f64, f64)> {
    let m = phase.len().min(96);
    let samples = (0..m).map(|k| {
        let i = k * phase.len() / m;
        let (re, im) = phase[i];
        let (s, c) = (2. * rate * u.v[i]).sin_cos();
        (t.v[i], re * c + im * s, im * c - re * s)
    });
    let peak = strongest::<BINS>(2. * t.step, 0, samples)?;
    (peak.strength > 0.55).then_some((0.5 * peak.rate, 0.5 * peak.phase))
}

pub(super) fn linear_phases(
    x: &Mat,
    residual: &[f64],
    scale: f64,
    circular: bool,
    mut accept: impl FnMut(usize, usize, [f64; 3]) -> Option<Expr>,
) -> Option<Expr> {
    let phase: Vec<_> = residual.iter().map(|&u| if circular { phasor(u / scale) } else { (u / scale, 0.) }).collect();
    let bank: Vec<_> = (0..x.cols())
        .filter_map(|i| {
            let v = x.col(i);
            let step = FRAC_PI_2 / ptp(&v);
            step.is_normal().then_some(Axis { i, j: None, power: 1, v, step })
        })
        .collect();
    let m = if circular { (phase.len() / 5).clamp(24, 56) } else { (phase.len() / 3).clamp(36, 152) };
    let angle = if circular { 1. } else { 2. };
    for seed in candidates(&bank, &phase, m, if circular { 0.58 } else { 0.29 }).into_iter().take(6) {
        let (a, b) = (&bank[seed.fast], &bank[seed.slow]);
        if let Some((rate, offset)) = other_peak::<257>(&phase, a, b, seed.rate)
            && let Some(law) = accept(a.i, b.i, [angle * rate, angle * seed.rate, angle * offset])
        {
            return Some(law);
        }
    }
    None
}

struct Wave<'a> {
    trend: Trend,
    axes: [&'a Axis; 2],
    rates: [f64; 2],
    offset: f64,
}

impl Wave<'_> {
    fn refine(&mut self, x: &Mat, y: &[f64]) -> Option<()> {
        let start = (self.trend.clone(), self.rates, self.offset);
        rehearsed(|effort| {
            (self.trend, self.rates, self.offset) = start.clone();
            self.iterate(x, y, effort)
        })
    }

    fn iterate(&mut self, x: &Mat, y: &[f64], effort: Effort) -> Result<(), Stop> {
        let (n, d) = x.shape();
        let mut jac = Mat::zeros(n, d + 5);
        let mut rhs = vec![0.; n];
        for iteration in 0..=10 {
            let gain = self.trend.gain;
            for (i, r) in rhs.iter_mut().enumerate() {
                let t = self.axes[0].v[i];
                let u = self.axes[1].v[i];
                let (s, c) = (self.rates[0] * t + self.rates[1] * u + self.offset).sin_cos();
                let e = (y[i] - self.trend.at(x.row(i))) / gain;
                let w = (1. + e * e).sqrt().recip();
                *r = w * (e * c - s);
                let slope = w * (e * s + c);
                let row = jac.row_mut(i);
                for (p, v) in row.iter_mut().zip(x.row(i)) {
                    *p = w * c * v;
                }
                row[d..].copy_from_slice(&[w * c, w * s, slope * t, slope * u, slope]);
            }
            let error = max_abs(&rhs);
            if effort == Effort::Trial && error < 1e-6 {
                return Err(Stop::Unsure);
            }
            if error < 64. * f64::EPSILON || iteration == 10 {
                self.offset -= PI * (self.offset / PI).round();
                return if error < 1e-8 { Ok(()) } else { Err(Stop::Reject) };
            }
            if iteration >= 5 && effort.above(error, 0.05)? {
                break;
            }
            let step =
                if effort == Effort::Trial { Normal::new(&jac)?.fit(&jac, &rhs) } else { lstsq_gelsy(&jac, &rhs, Some(1e-14)).map_err(|_| Stop::Reject)?.x };
            axpy(gain, &step[..=d], &mut self.trend.beta);
            self.trend.gain += gain * step[d + 1];
            self.rates[0] += step[d + 2];
            self.rates[1] += step[d + 3];
            self.offset += step[d + 4];
        }
        Err(Stop::Reject)
    }

    fn balance(&mut self, x: &Mat, y: &[f64]) -> Option<()> {
        let d = x.cols();
        let size = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let mut a = Mat::zeros(y.len(), d + 5);
        let mut rhs = vec![0.; y.len()];
        let mut active = vec![true; d + 1];
        for (i, b) in self.trend.beta.iter_mut().enumerate() {
            let scale = if i == d { 1. } else { x.col_iter(i).map(f64::abs).fold(0., f64::max) };
            if b.abs() * scale <= 1e-12 * size {
                active[i] = false;
                *b = 0.;
            }
        }
        let fast = self.axes[0];
        let roundoff = fast.power > 1;
        if roundoff && self.offset.abs() < 1e-12 {
            self.offset = 0.;
        }
        let shifted = !roundoff || self.offset != 0.;
        let evaluated = roundoff.then(|| Columns::new(x).eval(&(Expr::float(self.rates[0]) * fast.expr())));
        for (i, row) in x.row_iter().enumerate() {
            let t = self.axes[0].v[i];
            let u = self.axes[1].v[i];
            let first = evaluated.as_ref().map_or(self.rates[0] * t, |v| v[i]);
            let second = self.rates[1] * u;
            let h = (first + second + self.offset).tan();
            let bypass = self.trend.at(row);
            let derivative = self.trend.gain * (1. + h * h);
            let w = if roundoff {
                let volume = first.abs() + second.abs() + self.offset.abs();
                (y[i].abs() + bypass.abs() + self.trend.gain.abs() + derivative.abs() * volume).recip()
            } else {
                (y[i].abs() + 0.01 * size.min(1.)).recip()
            };
            let slope = w * derivative;
            rhs[i] = w * (y[i] - (bypass + self.trend.gain * h));
            let r = a.row_mut(i);
            for j in 0..d {
                if active[j] {
                    r[j] = w * row[j];
                }
            }
            r[d..].copy_from_slice(&[if active[d] { w } else { 0. }, w * h, slope * t, slope * u, if shifted { slope } else { 0. }]);
        }
        let step = lstsq_gelsy(&a, &rhs, Some(1e-14)).ok()?.x;
        axpy(1., &step[..=d], &mut self.trend.beta);
        self.trend.gain += step[d + 1];
        self.rates[0] += step[d + 2];
        self.rates[1] += step[d + 3];
        self.offset += step[d + 4];
        Some(())
    }

    fn signal(&self, number: fn(f64) -> Expr) -> Expr {
        let active = self.axes.iter().zip(self.rates).filter(|(axis, rate)| rate.abs() * max_abs(&axis.v) > 1e-12);
        let mut phase = Expr::sum(active.map(|(axis, rate)| number(rate) * axis.expr()));
        if self.offset.abs() > 1e-12 {
            phase = phase + number(self.offset);
        }
        number(self.trend.gain) * phase.tan()
    }

    fn signed(&self, x: &Mat, y: &[f64]) -> Option<Expr> {
        self.trend.signed(x, y, |number| self.signal(number))
    }
}

impl Trend {
    fn signed(&self, x: &Mat, y: &[f64], signal: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        let cols = Columns::new(x);
        let size = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let law = super::with_trend(signal(number), x, &self.beta, size, number);
            if let Some(pred) = predict(&law, &cols)
                && pred.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * size.min(1.))
                && fvu(&pred, y)? <= 1e-22
            {
                return Some(law);
            }
        }
        None
    }
}

fn find_wave<const BINS: usize>(x: &Mat, y: &[f64], trend: &Trend, bank: &[Axis], phase: &[Phasor], emit: impl Fn(&Wave<'_>) -> Option<Expr>) -> Option<Expr> {
    for seed in candidates(bank, phase, (phase.len() / 5).clamp(24, 40), 0.52).into_iter().take(6) {
        let axes = [&bank[seed.fast], &bank[seed.slow]];
        let Some((rate, offset)) = other_peak::<BINS>(phase, axes[0], axes[1], seed.rate) else { continue };
        let mut wave = Wave { trend: trend.clone(), axes, rates: [rate, seed.rate], offset };
        if wave.refine(x, y).is_some() {
            if let Some(law) = emit(&wave) {
                return Some(law);
            }
            if wave.balance(x, y).is_some()
                && let Some(law) = emit(&wave)
            {
                return Some(law);
            }
        }
    }
    None
}

pub(super) fn one_sided(x: &Mat, y: &[f64]) -> Option<Expr> {
    let gain = median(y);
    if !gain.is_normal() || gain <= 0. {
        return None;
    }
    let trend = Trend { beta: vec![0.; x.cols() + 1], gain };
    let phase = trend.phase(y)?;
    let bank = Axis::bank(x);
    find_wave::<1793>(x, y, &trend, &bank, &phase, |wave| super::finish(x, y, gain, |num| super::with_trend(wave.signal(num), x, &wave.trend.beta, gain, num)))
}

pub(super) fn weighted(x: &Mat, y: &[f64], weight: super::Atom) -> Option<Expr> {
    let d = x.cols();
    let mut lifted = Mat::zeros(x.rows(), d + 1);
    let mut target = Vec::with_capacity(y.len());
    for (i, row) in x.row_iter().enumerate() {
        let w = weight.value(row);
        target.push(w * y[i]);
        let h = lifted.row_mut(i);
        h[d] = w;
        for (u, a) in h.iter_mut().zip(row) {
            *u = w * a;
        }
    }
    let (trend, phase) = Trend::estimate(&lifted, &target)?;
    let bank = Axis::bank(x);
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    find_wave::<1025>(&lifted, &target, &trend, &bank, &phase, |wave| {
        let (&inner, bypass) = wave.trend.beta.split_last()?;
        super::finish(x, y, scale, |num| {
            let c = if inner.abs() < 1e-12 * wave.trend.gain.abs() { Expr::zero() } else { num(inner) };
            let signal = (wave.signal(num) + c) / weight.expr();
            super::with_trend(signal, x, bypass, scale, num)
        })
    })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 80 || !(1..=9).contains(&d) || n != y.len() || !x.is_finite() {
        return None;
    }
    let (trend, residual) = Trend::locate(x, y)?;
    if let Some(law) = denominator::propose(x, y, &trend, &residual) {
        return Some(law);
    }
    let phase = trend.phase(&residual)?;
    let bank = Axis::bank(x);
    if let Some(law) = rational::propose(x, y, &trend, &phase, &bank) {
        return Some(law);
    }
    if let Some(law) = find_wave::<1025>(x, y, &trend, &bank, &phase, |wave| wave.signed(x, y)) {
        return Some(law);
    }
    if let Some(law) = sections::recover(x, y, &trend, &phase, &bank) {
        return Some(law);
    }
    mixture::propose(x, y, trend, &bank, phase)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn sample(seed: u64, width: f64) -> Mat {
        Mat::from_vec(256, 5, Generator::new(seed).uniform_vec(-width, width, 256 * 5))
    }

    #[test]
    fn independent_turns_transfer_to_a_wider_panel_with_nuisance_columns() {
        let train = sample(831, 5.);
        let test = Columns::new(&sample(912, 8.));
        for law in [
            "4.81-15.91*x4+0.9*x1-1.92*tan(5.631*x1*x3+2.748*x2**2-0.64)",
            "-5.8*x0+7.13*x3+0.32*tan(-17.294*x4**2+4.913*x1+0.35)",
            "2.5+x3+2.073*tan(12.54*x0-7.18*x4+0.93)",
            "231.5*x3-311*x1+0.07*tan(6.415*x3*x4-9.91*x2**2+0.254)",
        ] {
            let truth = parse(law).unwrap();
            let y = Columns::new(&train).eval(&truth);
            let recovered = propose(&train, &y).unwrap_or_else(|| panic!("lost {law}"));
            let error = fvu(&test.eval(&recovered), &test.eval(&truth)).unwrap();
            assert!(error < 1e-20, "{law} -> {recovered}, FVU {error}");
        }
    }
    #[test]
    fn a_repeated_coordinate_exposes_the_fast_clock_off_its_poles() {
        let draw = |seed| Mat::from_vec(400, 3, Generator::new(seed).uniform_vec(-7., 7., 1200));
        let x = draw(7719);
        let truth = parse("0.84*x2 + 1.73*tan(17.42*x2*x0**2-3.41*x1+0.29)").unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap();
        let new = Columns::new(&draw(513));
        assert!(fvu(&new.eval(&law), &new.eval(&truth)).unwrap() < 1e-14, "{law}");
        y[83] += 0.1;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_weaker_pole_lattice_can_hide_under_a_stronger_one() {
        let draw = |seed| Mat::from_vec(400, 4, Generator::new(seed).uniform_vec(-7., 7., 1600));
        let x = draw(5065);
        let test = Columns::new(&draw(2745));
        let law = parse("1.41*x1-1.6*tan(2.13*x0*x2+0.38)+4.33*tan(1.7*x3-0.6)").unwrap();
        let mut y = Columns::new(&x).eval(&law);
        let found = propose(&x, &y).unwrap();
        assert!(fvu(&test.eval(&found), &test.eval(&law)).unwrap() < 1e-18, "{found}");
        y[51] = -y[51];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_single_mismatched_sign_vetoes_a_spectral_line() {
        let x = sample(805, 4.);
        let mut y = Columns::new(&x).eval(&parse("x1+2.1*tan(4.5*x3*x4-2.67*x1+0.23)").unwrap());
        assert!(propose(&x, &y).is_some());
        y[255] = -y[255];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn cauchy_marginals_alone_do_not_identify_a_law() {
        let x = sample(161, 3.);
        let draws = Generator::new(280).uniform_vec(-FRAC_PI_2, FRAC_PI_2, x.rows());
        let y: Vec<_> = x.row_iter().zip(draws).map(|(r, u)| 1.8 * r[2] - 4.3 * r[0] + u.tan()).collect();
        assert!(propose(&x, &y).is_none());
    }
}
