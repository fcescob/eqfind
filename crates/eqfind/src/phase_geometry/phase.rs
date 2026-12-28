use super::spectrum::strongest;
use super::{Atom, Expr, Mat, Panel, all_finite, axpy, dot, max_abs, median, norm, qr, solve, wrap};
use std::f64::consts::FRAC_PI_8;

#[derive(Clone, Copy)]
struct Seed {
    atom: Atom,
    width: f64,
    rate: f64,
    bias: f64,
    score: f64,
}

fn peaks<const BINS: usize>(d: &Panel<'_>, rows: &[usize], trim: bool) -> Vec<Seed> {
    let phasors: Vec<_> =
        d.y.iter()
            .map(|&y| {
                let t = y / d.scale;
                let f = 2. / (1. + t * t);
                (f - 1., f * t)
            })
            .collect();
    let mut seeds = Vec::new();
    let mut magnitudes = vec![0.; rows.len()];
    let floor = (2.5 / (rows.len() as f64).sqrt()).max(1. / 3.);
    for &atom in &d.axes {
        for (u, &i) in magnitudes.iter_mut().zip(rows) {
            *u = atom.value(d.x.row(i)).abs();
        }
        let cut = if trim { magnitudes.len() * 4 / 5 } else { magnitudes.len() - 1 };
        let width = *magnitudes.select_nth_unstable_by(cut, f64::total_cmp).1;
        if !(1e-18..1e18).contains(&width) {
            continue;
        }
        let samples = rows.iter().filter_map(|&i| {
            let t = atom.value(d.x.row(i));
            let (a, b) = phasors[i];
            (t.abs() <= width).then_some((t, a, b))
        });
        if let Some(line) = strongest::<BINS>(2. * FRAC_PI_8 / width, 2, samples)
            && line.strength > floor
        {
            seeds.push(Seed { atom, width, rate: 0.5 * line.rate, bias: 0.5 * line.phase, score: line.strength });
        }
    }
    seeds.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    seeds
}

#[derive(Clone, Copy)]
enum Feature {
    Laurent(Atom),
    Curvature(Atom),
}

impl Feature {
    fn value(self, t: f64, row: &[f64]) -> f64 {
        match self {
            Self::Laurent(a) => a.value(row),
            Self::Curvature(z) => t * z.value(row).powi(2),
        }
    }

    fn expr(self, t: &Expr) -> Expr {
        match self {
            Self::Laurent(a) => a.expr(),
            Self::Curvature(z) => t * z.expr().powi(2),
        }
    }
}

#[derive(Clone)]
struct Phase {
    gain: f64,
    bias: f64,
    carrier: Atom,
    rate: f64,
    terms: Vec<(Feature, f64)>,
    modulation: Option<(Atom, f64)>,
}

impl Phase {
    fn expression(&self, number: fn(f64) -> Expr) -> Expr {
        let t = self.carrier.expr();
        let mut carrier = number(self.rate) * &t;
        if let Some((v, k)) = self.modulation {
            carrier = carrier * (number(k) * v.expr()).cos();
        }
        let b = if self.bias.abs() < 1e-13 { Expr::zero() } else { number(self.bias) };
        let drift = Expr::sum(self.terms.iter().map(|&(v, a)| number(a) * v.expr(&t)));
        number(self.gain) * (carrier + drift + b).tan()
    }

    fn fit(&mut self, d: &Panel<'_>, ids: &[usize], polish: bool) -> Option<(Mat, Vec<f64>)> {
        let width = 3 + self.terms.len() + usize::from(self.modulation.is_some());
        let mut a = Mat::zeros(ids.len(), width);
        let mut r = vec![0.; ids.len()];
        let mut previous = f64::INFINITY;
        for _ in 0..if polish { 5 } else { 14 } {
            for (j, &i) in ids.iter().enumerate() {
                let row = d.x.row(i);
                let jac = a.row_mut(j);
                let t = self.carrier.value(row);
                jac[1] = 1.;
                jac[2] = t;
                if let Some((v, k)) = self.modulation {
                    let z = v.value(row);
                    let (s, c) = (k * z).sin_cos();
                    jac[2] *= c;
                    jac[width - 1] = -self.rate * t * z * s;
                }
                let mut angle = self.rate * jac[2] + self.bias;
                for ((v, b), z) in self.terms.iter().zip(&mut jac[3..]) {
                    *z = v.value(t, row);
                    angle += b * *z;
                }
                let y = d.y[i] / self.gain;
                if polish {
                    let (s, c) = angle.sin_cos();
                    let w = 1. / (1. + y.abs());
                    r[j] = w * (y * c - s);
                    jac[0] = w * s;
                    for z in &mut jac[1..] {
                        *z *= w * (y * s + c);
                    }
                } else {
                    r[j] = wrap(y.atan() - angle);
                    jac[0] = y / (1. + y * y);
                }
            }
            let loss = dot(&r, &r);
            if !polish && (loss < 1e-26 * ids.len() as f64 || loss >= previous * (1. - 1e-9)) {
                break;
            }
            if polish && loss > 1e-6 * ids.len() as f64 {
                return None;
            }
            previous = loss;
            let step = solve(&mut a, &r)?;
            let alpha = step[0].abs().max(1.).recip();
            self.gain *= (alpha * step[0]).exp();
            self.bias = wrap(self.bias + alpha * step[1]);
            self.rate += alpha * step[2];
            for ((_, b), e) in self.terms.iter_mut().zip(&step[3..]) {
                *b += alpha * e;
            }
            if let Some((_, k)) = &mut self.modulation {
                *k += alpha * step[width - 1];
            }
        }
        (self.gain.is_normal() && self.rate.is_finite() && a.is_finite() && all_finite(&r)).then_some((a, r))
    }

    fn finish(mut self, d: &Panel<'_>) -> Option<Expr> {
        let all: Vec<_> = (0..d.y.len()).collect();
        self.fit(d, &all, true)?;
        d.finish(|number| self.expression(number))
    }

    fn next(&self, d: &Panel<'_>, ids: &[usize], a: Mat, mut residual: Vec<f64>) -> Option<(Feature, f64)> {
        let q = qr(&a).0.t();
        for row in q.row_iter() {
            axpy(-dot(&residual, row), row, &mut residual);
        }
        let mut best = 0.09 * dot(&residual, &residual);
        let mut winner = None;
        let mut col = vec![0.; ids.len()];
        let mut test = |feature: Feature| {
            for (z, &i) in col.iter_mut().zip(ids) {
                let row = d.x.row(i);
                *z = feature.value(self.carrier.value(row), row);
            }
            let total = dot(&col, &col);
            let length = total - q.row_iter().map(|u| dot(u, &col).powi(2)).sum::<f64>();
            if length > 1e-9 * total {
                let cov = dot(&residual, &col);
                let gain = cov * cov / length;
                if gain > best * (1. + 1e-9) {
                    best = gain;
                    winner = Some((feature, cov / length));
                }
            }
        };
        for &a in &d.axes {
            if matches!(a, Atom::Axis(_) | Atom::Inverse(_)) {
                test(Feature::Curvature(a));
            }
        }
        for &a in &d.axes {
            if a != self.carrier {
                test(Feature::Laurent(a));
            }
            let Atom::Inverse(i) = a else { continue };
            for &b in &d.axes {
                if let Atom::Inverse(j) = b
                    && j <= i
                {
                    test(Feature::Laurent(Atom::OverPair(None, i, j)));
                    for k in 0..d.x.cols() {
                        if k != i && k != j {
                            test(Feature::Laurent(Atom::OverPair(Some(k), i, j)));
                        }
                    }
                }
            }
        }
        winner
    }
}

fn pursue(d: &Panel<'_>, seed: Seed, rows: &[usize]) -> Option<Expr> {
    let mut phase = Phase { gain: d.scale, bias: seed.bias, carrier: seed.atom, rate: seed.rate, terms: Vec::new(), modulation: None };
    loop {
        let (jac, r) = phase.fit(d, rows, false)?;
        if max_abs(&r) < 1e-7 {
            return phase.finish(d);
        }
        if phase.terms.len() == 4 || norm(&r) > 0.65 * (rows.len() as f64).sqrt() {
            return None;
        }
        let (feature, b) = phase.next(d, rows, jac, r)?;
        if let Feature::Curvature(z) = feature {
            let square = -2. * b / phase.rate;
            if square > 0. && square.is_finite() {
                let mut trial = phase.clone();
                trial.modulation = Some((z, square.sqrt()));
                if let Some((_, r)) = trial.fit(d, rows, false)
                    && max_abs(&r) < 1e-7
                    && let Some(law) = trial.finish(d)
                {
                    return Some(law);
                }
            }
        }
        phase.terms.push((feature, b));
    }
}

pub(super) fn identify(d: &Panel<'_>) -> Option<Expr> {
    let mut rows: Vec<_> = (0..d.y.len()).collect();
    let seeds = peaks::<121>(d, &rows, true);
    let mut leverage: Vec<f64> = vec![0.; d.y.len()];
    for j in 0..d.x.cols() {
        let scale = median(&d.x.col_iter(j).map(f64::abs).collect::<Vec<_>>());
        if scale > 0. {
            for (w, v) in leverage.iter_mut().zip(d.x.col_iter(j)) {
                let z = v.abs() / scale;
                *w = w.max(0.5 * z).max(z.recip());
            }
        }
    }
    for seed in seeds.into_iter().take(3) {
        let exposure = |i: usize| leverage[i].max(seed.atom.value(d.x.row(i)).abs() / seed.width);
        let count = rows.len() * 9 / 20;
        rows.select_nth_unstable_by(count, |&i, &j| exposure(i).total_cmp(&exposure(j)));
        if let Some(law) = pursue(d, seed, &rows[..count]) {
            return Some(law);
        }
    }
    if rows.len() < 200 {
        return None;
    }
    let count = (rows.len() / 6).max(48);
    rows.select_nth_unstable_by(count, |&i, &j| leverage[i].total_cmp(&leverage[j]));
    let patch = &rows[..count];
    peaks::<193>(d, patch, false).into_iter().take(3).find_map(|s| pursue(d, s, patch))
}
