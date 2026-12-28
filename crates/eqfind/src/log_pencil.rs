//! Sparse logarithmic derivatives. In an exponential coordinate t, a pole
//! in d(log |y|)/dt integrates to a logarithm with an unknown residue. Fit
//! the primitive instead: projecting out the Laurent drift leaves a line
//! whose direction depends only on the pole, not on its residue. This works
//! with irregular abscissae and avoids differencing the observed ordinates.
use eqfind_core::check::fvu;
use eqfind_core::expr::limit_denominator;
use eqfind_core::{Expr, Mat, Num, values};
use std::array::from_fn;

const N: usize = 40;
const POWERS: [i32; 4] = [1, -1, 2, -2];
const MAX: usize = 2 + POWERS.len();
type Trace = [f64; N];

#[inline]
fn dot(a: &Trace, b: &Trace) -> f64 {
    let mut dots = [0.; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for k in 0..4 {
            dots[k] = a[k].mul_add(b[k], dots[k]);
        }
    }
    (dots[0] + dots[1]) + (dots[2] + dots[3])
}

#[inline]
fn subtract(v: &mut Trace, x: &Trace, a: f64) {
    for (v, &x) in v.iter_mut().zip(x) {
        *v = (-a).mul_add(x, *v);
    }
}

struct Drift {
    q: [Trace; MAX],
    r: [[f64; MAX]; MAX],
    rank: usize,
}

impl Drift {
    fn add(&mut self, mut v: Trace) -> bool {
        let n = self.rank;
        let norm = dot(&v, &v);
        for _ in 0..2 {
            for i in 0..n {
                let a = dot(&v, &self.q[i]);
                subtract(&mut v, &self.q[i], a);
                self.r[n][i] += a;
            }
        }
        let d = dot(&v, &v);
        if !(d > 1e-22 * norm && d.is_normal()) {
            return false;
        }
        self.r[n][n] = d.sqrt();
        let scale = self.r[n][n].recip();
        self.q[n] = v.map(|v| v * scale);
        self.rank += 1;
        true
    }

    fn remove(&self, mut v: Trace) -> Trace {
        for _ in 0..2 {
            for q in &self.q[..self.rank] {
                let a = dot(q, &v);
                subtract(&mut v, q, a);
            }
        }
        v
    }

    fn solve(&self, v: Trace) -> [f64; MAX] {
        let mut b = [0.; MAX];
        for (c, q) in b.iter_mut().zip(&self.q[..self.rank]) {
            *c = dot(q, &v);
        }
        for j in (0..self.rank).rev() {
            b[j] /= self.r[j][j];
            for i in 0..j {
                b[i] -= b[j] * self.r[j][i];
            }
        }
        b
    }
}

struct Axis {
    index: usize,
    log: bool,
    s: Trace,
    response: Trace,
    spread: f64,
}

#[derive(Clone, Copy)]
struct Model {
    rate: f64,
    tilt: f64,
    residue: f64,
    beta: [f64; MAX],
    loss: f64,
    step: f64,
    resolved: bool,
}

struct Chart<'a> {
    axis: &'a Axis,
    rate: f64,
    origin: f64,
    radius: f64,
    t: Trace,
    u: Trace,
    drift: Drift,
}

impl<'a> Chart<'a> {
    fn new(axis: &'a Axis, rate: f64) -> Option<Self> {
        let s = &axis.s;
        let (a, b) = (rate * s[0], rate * s[N - 1]);
        if !(a.abs().max(b.abs()) < 100. && (1e-5..35.).contains(&(b - a).abs())) {
            return None;
        }
        let t = s.map(|x| (rate * x).exp());
        let origin = t[0].midpoint(t[N - 1]);
        let radius = (t[0] - t[N - 1]).abs() * 0.5;
        let u = t.map(|v| (v - origin) / radius);
        let mut drift = Drift { q: [[0.; N]; MAX], r: [[0.; MAX]; MAX], rank: 0 };
        if !drift.add([1.; N]) || !drift.add(*s) {
            return None;
        }
        Some(Self { axis, rate, origin, radius, t, u, drift })
    }

    // Normalize the affine factor to 1 + h*u on [-1,1]. Its sign is fixed
    // there iff |h|<1. The implicit Newton step is orthogonal to the line
    // itself so it does not depend on the unknown multiplicative gain.
    fn locate(&self, target: Trace, mut h: f64) -> Option<Model> {
        let mut best = f64::INFINITY;
        let mut optimum = None;
        for _ in 0..12 {
            let arg = self.u.map(|u| h * u);
            let log = arg.map(f64::ln_1p);
            let v = self.drift.remove(log);
            let vv = dot(&v, &v);
            if !(vv > 1e-25) {
                break;
            }
            let gain = dot(&v, &target) / vv;
            let mut r = target;
            subtract(&mut r, &v, gain);
            let loss = dot(&r, &r);
            if !(loss < best && gain.is_normal()) {
                break;
            }
            best = loss;
            let mut dh = self.drift.remove(from_fn(|i| self.u[i] / (1. + arg[i])));
            let a = dot(&v, &dh) / vv;
            subtract(&mut dh, &v, a);
            let dd = dot(&dh, &dh);
            let tilt = h / (self.radius - h * self.origin);
            if loss <= 1e-6 * self.axis.spread && tilt.is_normal() {
                optimum = Some((h, tilt, gain, loss));
            }
            if loss < 1e-30 * self.axis.spread {
                break;
            }
            let step = dot(&dh, &r) / (dd * gain);
            if !step.is_finite() || step.abs() < 4e-15 {
                break;
            }
            h += step.clamp(-0.5 * (1. + h), 0.5 * (1. - h));
        }
        let (h, tilt, residue, loss) = optimum?;
        // Only the best pole needs a rate derivative. Remove both the
        // linear coefficients and the pole tangent from this last direction.
        let log = self.u.map(|v| (v * h).ln_1p());
        let mut z = self.axis.response;
        subtract(&mut z, &log, residue);
        let beta = self.drift.solve(z);
        let mut derivative = from_fn(|i| self.axis.s[i] * residue * h * self.t[i] / (self.radius * (1. + h * self.u[i])));
        for (&p, &b) in POWERS.iter().zip(&beta[2..self.drift.rank]) {
            for (i, d) in derivative.iter_mut().enumerate() {
                *d += self.axis.s[i] * f64::from(p) * b * self.t[i].powi(p);
            }
        }
        let v = self.drift.remove(log);
        let mut dh = self.drift.remove(self.u.map(|u| u / (1. + h * u)));
        let a = dot(&dh, &v) / dot(&v, &v);
        subtract(&mut dh, &v, a);
        let mut d = self.drift.remove(derivative);
        for q in [&v, &dh] {
            let a = dot(q, &d) / dot(q, q);
            subtract(&mut d, q, a);
        }
        let mut r = target;
        subtract(&mut r, &v, residue);
        let energy = dot(&d, &d);
        let step = dot(&r, &d) / energy;
        // A pole and a high-degree polynomial can be indistinguishable
        // over a short interval. Compare a relative perturbation of each
        // nonlinear parameter against the *projected* residual floor.
        let noise = loss + f64::EPSILON.powi(2) * (N as f64 + dot(&self.axis.response, &self.axis.response));
        let signal = (self.rate * self.rate * energy).min(dot(&dh, &dh) * (residue * h / (1. + tilt * self.origin)).powi(2)).min(dot(&v, &v) * residue.powi(2));
        let resolved = signal > 1e10 * noise;
        Some(Model { rate: self.rate, tilt, residue, beta, loss, step, resolved })
    }

    fn fit(&self) -> Option<Model> {
        let target = self.drift.remove(self.axis.response);
        if dot(&target, &target) < 1e-26 * self.axis.spread {
            return None;
        }
        let a = self.locate(target, 0.125);
        if a.as_ref().is_some_and(|m| m.loss < 1e-26 * self.axis.spread) {
            return a;
        }
        let b = self.locate(target, -0.125);
        a.into_iter().chain(b).min_by(|a, b| a.loss.total_cmp(&b.loss))
    }
}

fn short(v: f64) -> f64 {
    if let Some(q) = limit_denominator(v, 32)
        && (q.to_f64() - v).abs() <= 2e-5 * (1. + v.abs())
    {
        return q.to_f64();
    }
    v
}

fn number(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 4096)
        && q.to_f64() == x
    {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(x)
    }
}

impl Axis {
    fn render(&self, x: &Mat, y: &[f64], model: Model) -> Option<Expr> {
        if model.loss > 1e-20 * self.spread {
            return None;
        }
        let precision = 128. * f64::EPSILON * (1. + self.response.iter().map(|t| t.abs()).fold(0., f64::max));
        for snap in [true, false] {
            let round = |v| if snap { short(v) } else { v };
            let rate = round(model.rate);
            let tilt = round(model.tilt);
            let residue = round(model.residue);
            let beta = model.beta.map(round);
            if !tilt.is_normal() || !rate.is_normal() || !residue.is_normal() || !beta.iter().all(|v| v.is_finite()) {
                continue;
            }
            // Profiling the intercept last also removes the arbitrary units
            // of the pole coordinate. All snapped values must survive replay.
            let mut offset = 0.;
            for (&s, &w) in self.s.iter().zip(&self.response) {
                let t = (rate * s).exp();
                let mut left = w - beta[1] * s - residue * (1. + tilt * t).abs().ln();
                for (&p, &b) in POWERS.iter().zip(&beta[2..]) {
                    left -= b * t.powi(p);
                }
                offset += left;
            }
            let scale = (offset / N as f64).exp().copysign(y[0]);
            if !scale.is_normal() {
                continue;
            }
            let u = Expr::sym(self.index);
            let clock = |r: f64| if self.log { u.abs().pow(&number(r)) } else { (number(r) * &u).exp() };
            let mut amplitude = number(scale);
            let mut exponent = Vec::new();
            if self.log {
                amplitude = amplitude * u.abs().pow(&number(beta[1]));
            } else {
                exponent.push(number(beta[1]) * &u);
            }
            for (&p, &b) in POWERS.iter().zip(&beta[2..]) {
                if b != 0. {
                    exponent.push(number(b) * clock(rate * f64::from(p)));
                }
            }
            let factor = Expr::one() + number(tilt) * clock(rate);
            let factor = if tilt < 0. { factor.abs() } else { factor };
            let law = amplitude * factor.pow(&number(residue)) * Expr::sum(exponent).exp();
            if !model.resolved && law.floats().len() > 1 {
                continue;
            }
            let pred = values(&law, x);
            if fvu(&pred, y).is_some_and(|e| e < 1e-22) && pred.iter().zip(y).all(|(p, y)| (p - y).abs() <= precision * y.abs()) {
                return Some(law);
            }
        }
        None
    }

    fn search(&self, x: &Mat, y: &[f64]) -> Option<Expr> {
        let span = (self.s[N - 1] - self.s[0]).abs();
        let mut seeds = [[None; 2]; POWERS.len() + 1];
        let mut charts =
            [1., 2., 0.5, 4., 1. / span, 4. / span].into_iter().flat_map(|base| [base, -base]).filter_map(|rate| Chart::new(self, rate)).collect::<Vec<_>>();
        for (rank, seed) in seeds.iter_mut().enumerate() {
            if rank != 0 {
                let p = POWERS[rank - 1];
                charts.retain_mut(|chart| chart.drift.add(chart.t.map(|v| v.powi(p))));
            }
            for chart in &charts {
                if let Some(fit) = chart.fit() {
                    if let Some(law) = self.render(x, y, fit) {
                        return Some(law);
                    }
                    let slot = &mut seed[usize::from(chart.rate < 0.)];
                    if slot.is_none_or(|v: Model| fit.loss < v.loss) {
                        *slot = Some(fit);
                    }
                }
            }
        }
        // Continue a measured direction beyond the initial coordinate grid.
        for (rank, seed) in seeds.into_iter().enumerate() {
            for mut model in seed.into_iter().flatten() {
                for _ in 0..12 {
                    if !model.step.is_finite() || model.step.abs() < 1e-13 * model.rate.abs() {
                        break;
                    }
                    let limit = 0.4 * model.rate.abs();
                    // Backtrack on the profile loss rather than on a frozen
                    // denominator: the optimal pole moves with the rate.
                    let mut step = model.step.clamp(-limit, limit);
                    let next = (0..4).find_map(|_| {
                        let rate = model.rate + step;
                        step *= 0.5;
                        let mut chart = Chart::new(self, rate)?;
                        if !POWERS[..rank].iter().all(|&p| chart.drift.add(chart.t.map(|v| v.powi(p)))) {
                            return None;
                        }
                        chart.fit().filter(|v| v.loss < model.loss)
                    });
                    let Some(next) = next else { break };
                    model = next;
                    if let Some(law) = self.render(x, y, model) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 2 * N || !y.iter().all(|v| v.is_normal() && v.signum() == y[0].signum()) {
        return None;
    }
    let mut rows: Vec<_> = (0..x.rows()).collect();
    for index in 0..x.cols() {
        rows.sort_unstable_by(|&a, &b| x[(a, index)].total_cmp(&x[(b, index)]));
        // A short rational derivative can reverse direction only a few
        // times. This also discards nuisance columns before any factorization.
        let mut inc = None;
        let mut turns = 0;
        for r in rows.windows(2) {
            let (a, b) = (y[r[0]], y[r[1]]);
            if a == b {
                continue;
            }
            if inc.replace(b > a).is_some_and(|v| v != (b > a)) {
                turns += 1;
            }
            if turns > MAX {
                break;
            }
        }
        if turns > MAX || inc.is_none() {
            continue;
        }
        let sample: [usize; N] = from_fn(|i| rows[i * (rows.len() - 1) / (N - 1)]);
        let s = sample.map(|i| x[(i, index)]);
        if s.windows(2).filter(|p| p[0] != p[1]).count() < N / 2 {
            continue;
        }
        let response = sample.map(|i| y[i].abs().ln());
        let center = response.iter().sum::<f64>() / N as f64;
        let spread = response.iter().map(|z| (z - center).powi(2)).sum::<f64>();
        if spread < 1e-16 {
            continue;
        }
        for log in [false, true] {
            if log && s[0] * s[N - 1] <= 0. {
                continue;
            }
            let s = if log { s.map(|v| v.abs().ln()) } else { s };
            if let Some(law) = (Axis { index, log, s, response, spread }).search(x, y) {
                return Some(law);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transfer(f: impl Fn(f64) -> f64) {
        let draw = |width: f64| {
            let x = Mat::from_fn(247, 3, |i, j| width * ((i * [49, 101, 83][j] % 247) as f64 / 123. - 1.));
            let y = x.col_iter(1).map(&f).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(0.7);
        let e = propose(&x, &y).unwrap();
        let (test, expected) = draw(1.05);
        assert!(fvu(&values(&e, &test), &expected).unwrap() < 1e-18, "{e}");
        y[204] *= 1.01;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn unknown_poles_and_non_integral_rates_transfer() {
        transfer(|x| -2.135 * (1. + 0.734 * (1.381 * x).exp()).powf(-2.51) * (0.98 * x).exp());
        transfer(|x| (0.32 * x + 0.451 * (0.5 * x).exp() - 0.103 * (-0.5 * x).exp()).exp() * (1. - 0.371 * (0.5 * x).exp()).powf(1.79));
    }

    #[test]
    fn repeated_abscissae_do_not_establish_a_pole() {
        let x = Mat::from_fn(288, 1, |i, _| (i % 6) as f64);
        let y = x.col_iter(0).map(|t| 1. / (1. + (-t).exp())).collect::<Vec<_>>();
        assert!(propose(&x, &y).is_none());
    }
}
