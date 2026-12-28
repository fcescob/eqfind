//! Laurent polynomials in an exponential coordinate. When the growing
//! channel is large, the decaying one can be smaller than the uncertainty
//! in its fitted coefficients. Project out the lower bands, fix only a
//! short polynomial in the dominant band, then subtract in original units
//! and repeat. Reuse the same ordered QR for all three projections.
use super::{Expr, RHS, ROWS, Sample, Span, WIDTH, axpy, constant, dot, norm, times_exp};

const L: usize = 5;
const LIMIT: i32 = 8;
type Poly = [i32; L];
type Trace = [f64; ROWS];

fn eval(p: &Poly, x: f64) -> f64 {
    p.iter().rev().fold(0., |v, &a| v * x + f64::from(a))
}

// A projection on the last block is independent of every smaller
// exponential. Recover the shared gain there, not from ratios of y.
fn gains(qr: &Span) -> impl Iterator<Item = f64> + '_ {
    let b = qr.weights();
    let start = 2 * L;
    let coefficients: [f64; L] = std::array::from_fn(|j| b[start + j] * qr.scales[qr.rank] / qr.scales[start + j]);
    let peak = coefficients.iter().fold(0f64, |m, z| m.max(z.abs()));
    std::iter::once(1.).chain((1..=LIMIT).filter_map(move |k| {
        let unit = peak / f64::from(k);
        if !(1e-4..=1e4).contains(&unit) {
            return None;
        }
        let mut p = [0.; L];
        for (j, &a) in coefficients.iter().enumerate() {
            let q = a / unit;
            if (q - q.round()).abs() > 0.03 {
                return None;
            }
            let offset = (start + j) * WIDTH + start;
            axpy(q.round() * qr.scales[start + j], &qr.r[offset..][..=j], &mut p[..=j]);
        }
        let response = &qr.r[qr.rank * WIDTH + start..][..L];
        let gain = dot(&p, response) * qr.scales[qr.rank] / dot(&p, &p);
        (gain.is_normal() && (gain - 1.).abs() > 1e-9).then_some(gain)
    }))
}

struct Projection<'a> {
    qr: &'a Span,
    start: usize,
    noise: f64,
    bound: f64,
    cost: i32,
    best: Poly,
}

impl Projection<'_> {
    // In the last, weak band one diagonal can be smaller than roundoff.
    // Retain every coefficient compatible with the measured residual on
    // that row of R. Break ties below the noise floor by description cost.
    fn descend(&mut self, j: usize, v: [f64; L], p: &mut Poly) {
        let id = self.start + j;
        let col = &self.qr.r[id * WIDTH + self.start..][..=j];
        let unit = self.qr.scales[id];
        let pivot = col[j] * unit;
        let center = v[j] / pivot;
        let radius = self.bound / pivot;
        let mut lo = (center - radius).ceil().max(-f64::from(LIMIT)) as i32;
        let mut hi = (center + radius).floor().min(f64::from(LIMIT)) as i32;
        if j == 0 || self.start != 0 {
            let nearest = center.round() as i32;
            lo = lo.max(nearest);
            hi = hi.min(nearest);
        }
        for a in lo..=hi {
            let mut z = v;
            axpy(-f64::from(a) * unit, col, &mut z[..=j]);
            p[j] = a;
            if j != 0 {
                self.descend(j - 1, z, p);
                continue;
            }
            let err = norm(&z).max(self.noise);
            let cost = p.iter().map(|x| x.abs()).sum();
            if err < self.bound || err == self.bound && cost < self.cost {
                self.best = *p;
                self.bound = err;
                self.cost = cost;
            }
        }
    }
}

struct Ladder {
    x: Trace,
    y: Trace,
    exp: [Trace; 3],
    peak: f64,
}

impl Ladder {
    fn amplitudes(&self, qr: &Span, mut gain: f64) -> Option<([Poly; 3], f64)> {
        let n = qr.n;
        let mut residual = self.y;
        let mut bands = [[0; L]; 3];
        for band in (0..3).rev() {
            if band == 0 {
                // No evidence for even a unit constant in the weak band.
                if qr.scales[0] * gain < 32. * f64::EPSILON * self.peak {
                    return None;
                }
                if gain != 1. {
                    // A few ulps in the common gain can create a fictitious
                    // transient. Re-estimate it where even the largest short
                    // polynomial in the final band would be below roundoff.
                    let mut ratios = [0.; ROWS];
                    let mut count = 0;
                    let high = |i: usize| eval(&bands[2], self.x[i]) * self.exp[2][i] + eval(&bands[1], self.x[i]);
                    for i in 0..n {
                        let envelope = gain * f64::from(LIMIT) * (1. + self.x[i].abs()).powi(4) * self.exp[0][i];
                        if envelope <= 64. * f64::EPSILON * self.y[i].abs() {
                            ratios[count] = self.y[i] / high(i);
                            count += 1;
                        }
                    }
                    if count >= 8 {
                        gain = *ratios[..count].select_nth_unstable_by(count / 2, f64::total_cmp).1;
                        for (i, z) in residual[..n].iter_mut().enumerate() {
                            *z = self.y[i] - eval(&bands[2], self.x[i]) * self.exp[2][i] * gain - eval(&bands[1], self.x[i]) * gain;
                        }
                    }
                }
            }
            if band < 2 && (0..n).all(|i| residual[i].abs() <= 32. * f64::EPSILON * self.y[i].abs()) {
                break;
            }
            let start = band * L;
            let mut z = [0.; ROWS];
            for i in 0..n {
                z[i] = residual[i] * self.exp[0][i] / gain;
            }
            let mut v = [0.; L];
            for (j, q) in qr.q.chunks_exact(n).take(start + L).enumerate() {
                let a = dot(q, &z[..n]);
                axpy(-a, q, &mut z[..n]);
                if j >= start {
                    v[j - start] = a;
                }
            }
            let noise = 4. * f64::EPSILON * self.peak / gain;
            let mut fit = Projection { qr, start, noise, bound: 32. * noise, best: [0; L], cost: i32::MAX };
            fit.descend(L - 1, v, &mut [0; L]);
            if fit.cost == i32::MAX || band == 2 && fit.cost == 0 {
                return None;
            }
            bands[band] = fit.best;
            for (i, z) in residual[..n].iter_mut().enumerate() {
                *z -= eval(&fit.best, self.x[i]) * self.exp[band][i] * gain;
            }
        }
        for (i, &z) in residual[..n].iter().enumerate() {
            let mass: f64 = bands.iter().zip(&self.exp).map(|(p, e)| eval(&p.map(i32::abs), self.x[i].abs()) * e[i]).sum();
            if z.abs() > 32. * f64::EPSILON * mass * gain {
                return None;
            }
        }
        Some((bands, gain))
    }
}

fn fit(sample: &Sample, qr: &mut Span, axis: usize, rate: f64) -> Option<Expr> {
    let n = qr.n;
    let mut data = Ladder { x: [0.; ROWS], y: [0.; ROWS], exp: [[0.; ROWS], [1.; ROWS], [0.; ROWS]], peak: 0. };
    for (i, &r) in sample.rows.iter().enumerate() {
        let v = sample.x[(r, axis)];
        let t = rate * v;
        if !(-32.0..64.).contains(&t) {
            return None;
        }
        data.x[i] = v;
        data.y[i] = sample.y[r];
        data.exp[0][i] = (-t).exp();
        data.exp[2][i] = t.exp();
        data.peak = data.peak.max((data.exp[0][i] * data.y[i]).abs());
    }
    let positive = data.x[..n].iter().all(|&x| x >= 0.);
    let negative = data.x[..n].iter().all(|&x| x <= 0.);
    if positive || negative {
        for z in &mut data.x[..n] {
            *z = z.abs().sqrt();
        }
    }
    qr.rank = 0;
    for band in &data.exp {
        let mut column = [0.; ROWS];
        for i in 0..n {
            column[i] = band[i] * data.exp[0][i];
        }
        for _ in 0..L {
            qr.work().copy_from_slice(&column[..n]);
            if !(1e-14..=1.001).contains(&qr.project(RHS)) {
                return None;
            }
            qr.rank += 1;
            for (v, x) in column[..n].iter_mut().zip(&data.x) {
                *v *= x;
            }
        }
    }
    for (i, z) in qr.work().iter_mut().enumerate() {
        *z = data.y[i] * data.exp[0][i];
    }
    if !qr.project(RHS).is_finite() {
        return None;
    }
    gains(qr).find_map(|gain| {
        let (bands, gain) = data.amplitudes(qr, gain)?;
        let x = Expr::sym(axis);
        let t = if positive {
            x.clone().sqrt()
        } else if negative {
            (-x.clone()).sqrt()
        } else {
            x.clone()
        };
        let law = Expr::sum(bands.iter().enumerate().map(|(i, a)| {
            let amp = Expr::sum(a.iter().enumerate().filter(|&(_, &c)| c != 0).map(|(j, &c)| Expr::int(c.into()) * t.clone().powi(j as i64)));
            times_exp(amp, constant((i as f64 - 1.) * rate) * x.clone())
        }));
        sample.verify(if gain == 1. { law } else { Expr::float(gain) * law })
    })
}

pub(super) fn propose(sample: &Sample, qr: &mut Span, axis: usize, slope: f64) -> Option<Expr> {
    if qr.n < 32 {
        return None;
    }
    // A polynomial amplitude biases the log slope, especially on a short
    // interval. Try neighboring rates before fitting a free rational chart.
    let r = slope.round();
    let d = slope.signum();
    [r, r - d, r + d, r - 2. * d].into_iter().filter(|&v| v != 0.).find_map(|rate| fit(sample, qr, axis, rate))
}
