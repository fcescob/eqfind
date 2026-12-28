use super::super::spectrum::{strongest, strongest_real};
use super::super::trial::{CLOSED, Effort, Stop, rehearsed};
use super::{Expr, Mat, Problem, Residual, Word, affine_cauchy, axpy, dot, max_abs, norm};
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Cos,
    Tan,
    LogCos,
}

#[derive(Clone)]
struct Wave {
    mode: Mode,
    beta: Vec<f64>,
    gain: f64,
    bias: f64,
    rate: f64,
    other: f64,
}

impl Wave {
    fn refine(&mut self, data: &Problem<'_>, t: &[f64], second: Option<usize>, core: f64, effort: Effort) -> Result<f64, Stop> {
        let x = data.panel.x;
        let m = self.beta.len();
        let paired = second.is_some();
        let shifted = paired && self.mode == Mode::Tan && !data.context.reciprocal && data.context.word != super::ONE;
        let min_factor = if shifted { 0.17 * x.row_iter().map(|r| data.context.word.value(r).abs()).fold(0., f64::max) } else { 0. };
        let mut shift = 0.;
        let d = m + 3 + usize::from(paired) + usize::from(shifted);
        let mut jac = Mat::zeros(t.len(), d);
        let mut rhs = vec![0.; t.len()];
        let mut previous = f64::INFINITY;
        for iter in 0..27 {
            if !self.gain.is_normal() {
                return Err(Stop::Reject);
            }
            let mut used = 0;
            let mut open = 0_f64;
            for (i, &u) in t.iter().enumerate() {
                let a = x.row(i);
                if iter < 13 && (u.abs() > core || shifted && data.context.word.value(a).abs() < min_factor) {
                    continue;
                }
                let v = second.map_or(0., |j| a[j]);
                let (s, c) = (self.rate * u + self.other * v + self.bias).sin_cos();
                let residual = data.z[i] - shift * data.y[i] - dot(data.panel.design.row(i), &self.beta);
                let gain = self.gain;
                let (loss, linear, amplitude, slope) = match self.mode {
                    Mode::Cos => (residual - gain * c, 1., c, -gain * s),
                    Mode::Tan => {
                        open = open.max(c.abs());
                        let w = gain.abs() / residual.hypot(gain);
                        (w * (residual * c - gain * s), w * c, w * s, w * (residual * s + gain * c))
                    }
                    Mode::LogCos => {
                        let r = (2. * residual / gain).exp();
                        (0.5 * gain * (r - c * c), r, r * residual / gain, -gain * s * c)
                    }
                };
                rhs[used] = loss;
                let row = jac.row_mut(used);
                for (p, h) in row.iter_mut().zip(data.panel.design.row(i)) {
                    *p = linear * h;
                }
                row[m..m + 3].copy_from_slice(&[amplitude, slope, slope * u]);
                if paired {
                    row[m + 3] = slope * v;
                }
                if shifted {
                    row[d - 1] = linear * data.y[i];
                }
                used += 1;
            }
            if used < 3 * d {
                return Err(Stop::Reject);
            }
            if used < t.len() {
                jac.as_mut_slice()[used * d..].fill(0.);
                rhs[used..].fill(0.);
            }
            let error = max_abs(&rhs) / self.gain.abs();
            if effort == Effort::Trial {
                if iter > 13 && error < 1e-6 {
                    return Err(if self.mode == Mode::Tan && open < CLOSED { Stop::Reject } else { Stop::Unsure });
                }
                if iter > 13 && (error >= previous * (1. + 1e-6) || iter == 26) {
                    return Err(Stop::Reject);
                }
            } else if iter > 13 && (error < 1e-14 || error >= previous || iter == 26) {
                if !(error < 1e-7) {
                    return Err(Stop::Reject);
                }
                break;
            }
            if (6..13).contains(&iter) && effort.above(error, 0.15)? {
                return Err(Stop::Reject);
            }
            previous = error;
            let step = effort.solve(&mut jac, &rhs)?;
            axpy(1., &step[..m], &mut self.beta);
            self.gain += step[m];
            self.bias += step[m + 1];
            self.rate += step[m + 2];
            if paired {
                self.other += step[m + 3];
            }
            if shifted {
                shift += step[d - 1];
            }
        }
        Ok(shift)
    }

    fn fit(self, data: &Problem<'_>, word: Word, t: &[f64], second: Option<usize>, core: f64) -> Option<Expr> {
        let (wave, shift) = rehearsed(|effort| {
            let mut wave = self.clone();
            wave.refine(data, t, second, core, effort).map(|shift| (wave, shift))
        })?;
        wave.emit(data, word, second, shift)
    }

    fn emit(&self, data: &Problem<'_>, word: Word, second: Option<usize>, shift: f64) -> Option<Expr> {
        data.finish(&self.beta, shift, |num| {
            let mut q = num(self.rate) * word.expr();
            if let Some(j) = second {
                q = q + num(self.other) * Expr::sym(j);
            }
            let k = (self.bias / FRAC_PI_2).round();
            let delta = self.bias - k * FRAC_PI_2;
            if delta.abs() > 1e-12 {
                q = q + num(delta);
            }
            let turns = (k as i64).rem_euclid(4);
            let wave = if self.mode == Mode::Tan {
                if turns % 2 == 0 { q.tan() } else { -Expr::one() / q.tan() }
            } else {
                let value = match turns {
                    0 => q.cos(),
                    1 => -q.sin(),
                    2 => -q.cos(),
                    _ => q.sin(),
                };
                if self.mode == Mode::LogCos { value.abs().log() } else { value }
            };
            num(self.gain) * wave
        })
    }
}

fn line(t: &[f64], mode: Mode, values: &[f64], size: f64) -> Option<([f64; 2], f64)> {
    let mut a: Vec<_> = t.iter().map(|v| v.abs()).collect();
    let core = (*a.select_nth_unstable_by(t.len() * 3 / 4, f64::total_cmp).1).min(max_abs(t));
    if !core.is_normal() || !size.is_normal() {
        return None;
    }
    let points = t.iter().zip(values).filter(|(v, _)| v.abs() <= core).map(|(&v, &r)| (v, r / size)).take(160);
    let step = FRAC_PI_2 / core;
    let p = if mode == Mode::Tan {
        let lift = |(v, u)| {
            let c = 2. / (1. + u * u);
            (v, c - 1., u * c)
        };
        strongest::<257>(step, 1, points.map(lift))?
    } else {
        strongest_real::<257>(step, 1, points)?
    };
    if p.strength < if mode == Mode::Tan { 0.48 } else { 0.44 } {
        return None;
    }
    let f = if mode == Mode::Cos { 1. } else { 0.5 };
    Some(([p.rate * f, p.phase * f], core))
}

pub(super) fn single(data: &Problem<'_>, r: &Residual, word: Word, t: &[f64]) -> Option<Expr> {
    let rms = norm(&r.values) / (t.len() as f64).sqrt();
    for mode in [Mode::Cos, Mode::Tan] {
        if mode == Mode::Cos && max_abs(&r.values) > 3. * rms {
            continue;
        }
        let size = if mode == Mode::Tan { r.size } else { rms };
        if let Some(([rate, bias], core)) = line(t, mode, &r.values, size) {
            let gain = if mode == Mode::Cos { std::f64::consts::SQRT_2 * rms } else { size };
            let wave = Wave { mode, beta: r.beta.clone(), gain, bias, rate, other: 0. };
            if let Some(law) = wave.fit(data, word, t, None, core) {
                return Some(law);
            }
        }
    }
    let mut v = r.values.clone();
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    let upper = v[n - 1] - v[n / 2];
    let lower = v[n / 2] - v[0];
    if upper.max(lower) < 2. * upper.min(lower) {
        return None;
    }
    let gain = ((v[3 * n / 4] - v[n / 4]) / 1f64.asinh()).copysign(lower - upper);
    if !gain.is_normal() {
        return None;
    }
    let b = if gain > 0. { v[n - 1] } else { v[0] };
    let mut avg = 0.;
    for (p, &a) in v.iter_mut().zip(&r.values) {
        *p = (2. * (a - b) / gain).exp();
        avg += *p;
    }
    for p in &mut v {
        *p -= avg / n as f64;
    }
    let size = norm(&v) / (n as f64).sqrt();
    let mode = Mode::LogCos;
    let ([rate, bias], core) = line(t, mode, &v, size)?;
    let mut beta = r.beta.clone();
    *beta.last_mut()? += b;
    Wave { mode, beta, gain, bias, rate, other: 0. }.fit(data, word, t, None, core)
}

pub(super) fn paired(data: &Problem<'_>, r: &Residual) -> Option<Expr> {
    let x = data.panel.x;
    let rms = norm(&r.values) / (r.values.len() as f64).sqrt();
    let (mode, scale, gain) = if r.tails && data.context != super::PLAIN {
        (Mode::Tan, r.size, r.size)
    } else {
        if max_abs(&r.values) > 2.35 * rms || !rms.is_normal() {
            return None;
        }
        let kurt = r.values.iter().map(|v| (v / rms).powi(4)).sum::<f64>() / r.values.len() as f64;
        if !(1.2..1.94).contains(&kurt) {
            return None;
        }
        (Mode::Cos, rms, std::f64::consts::SQRT_2 * rms)
    };
    affine_cauchy::linear_phases(x, &r.values, scale, mode == Mode::Tan, |a, b, [rate, other, bias]| {
        let wave = Wave { mode, beta: r.beta.clone(), gain, bias, rate, other };
        wave.fit(data, Word::axis(a), &x.col(a), Some(b), f64::INFINITY)
    })
}

pub(super) fn tangent_seed(t: &[f64], values: &[f64], size: f64) -> Option<[f64; 2]> {
    line(t, Mode::Tan, values, size).map(|(p, _)| p)
}
