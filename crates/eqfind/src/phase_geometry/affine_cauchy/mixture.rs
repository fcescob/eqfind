use super::super::{solve, spectrum::strongest, wrap};
use super::{Axis, Expr, Mat, Phasor, Trend, median};

const MAX_TERMS: usize = 3;

#[derive(Clone, Copy)]
struct Term<'a> {
    axis: &'a Axis,
    rate: f64,
    bias: f64,
    gain: f64,
}

impl Term<'_> {
    fn angle(&self, x: &Mat, i: usize) -> f64 {
        let v = match self.axis.j {
            Some(j) if j != self.axis.i => self.rate * x[(i, j)] * x[(i, self.axis.i)],
            _ => self.rate * self.axis.v[i],
        };
        v + self.bias
    }

    fn expression(&self, number: fn(f64) -> Expr) -> Expr {
        let angle = number(self.rate) * self.axis.expr();
        let b = if self.bias.abs() < 1e-12 { Expr::zero() } else { number(self.bias) };
        number(self.gain) * (angle + b).tan()
    }
}

fn line<'a>(phase: &[Phasor], bank: &'a [Axis], terms: &[Term<'_>], scale: f64) -> Option<Term<'a>> {
    let mut best = 0.28;
    let mut winner = None;
    let n = phase.len();
    let m = n.min(144);
    for axis in bank {
        if terms.iter().any(|t| std::ptr::eq(t.axis, axis)) {
            continue;
        }
        let samples = (0..m).map(|p| {
            let i = p * n / m;
            (axis.v[i], phase[i].0, phase[i].1)
        });
        let peak = if axis.j.is_some() { strongest::<769>(2. * axis.step, 2, samples) } else { strongest::<193>(2. * axis.step, 2, samples) };
        let Some(p) = peak else { continue };
        if p.strength < 0.27 {
            continue;
        }
        let (mut rate, mut bias) = (p.rate, p.phase);
        for iter in 0..=3 {
            let (mut g, mut h, mut a, mut b, mut c) = (0., 0., 0., 0., 0.);
            for (&(re, im), &v) in phase.iter().zip(&axis.v) {
                let (s, q) = (rate * v + bias).sin_cos();
                let w = re * q + im * s;
                let z = im * q - re * s;
                g += z * v;
                h += z;
                a += w * v * v;
                b += w * v;
                c += w;
            }
            let det = a * c - b * b;
            if !(det > 0. && c > 0.) {
                break;
            }
            if iter == 3 {
                let fraction = c / n as f64;
                if fraction > best {
                    best = fraction;
                    winner = Some(Term { axis, rate: rate * 0.5, bias: bias * 0.5, gain: fraction * scale });
                }
            } else {
                rate += (g * c - h * b) / det;
                bias += (h * a - g * b) / det;
            }
        }
    }
    winner
}

fn fit(x: &Mat, y: &[f64], trend: &mut Trend, terms: &mut [Term<'_>], robust: bool) -> Option<f64> {
    let m = trend.beta.len();
    let mut jac = Mat::zeros(y.len(), m + 3 * terms.len());
    let mut rhs = vec![0.; y.len()];
    for iteration in 0..=12 {
        let mut high: f64 = 0.;
        for (i, &v) in y.iter().enumerate() {
            let mut r = v - trend.at(x.row(i));
            let length = trend.gain.hypot(r);
            let row = jac.row_mut(i);
            row[..m - 1].copy_from_slice(x.row(i));
            row[m - 1] = 1.;
            let mut product = 1.;
            let mut grad = [0.; MAX_TERMS];
            for (j, term) in terms.iter().enumerate() {
                let (s, c) = term.angle(x, i).sin_cos();
                for t in &mut row[..m] {
                    *t *= c;
                }
                for (earlier, previous) in terms[..j].iter().enumerate() {
                    let k = m + 3 * earlier;
                    row[k] *= c;
                    row[k + 1] = row[k + 1] * c - term.gain * grad[earlier] * s;
                    row[k + 2] = row[k + 1] * previous.axis.v[i];
                    grad[earlier] *= c;
                }
                let k = m + 3 * j;
                let angle = r * s + term.gain * product * c;
                row[k] = product * s;
                row[k + 1] = angle;
                row[k + 2] = angle * term.axis.v[i];
                grad[j] = product * s;
                r = r * c - term.gain * product * s;
                product *= c;
            }
            high = high.max((r / length).abs());
            let w = if robust { (0.12 * length).hypot(r).recip() } else { length.recip() };
            rhs[i] = w * r;
            for v in row {
                *v *= w;
            }
        }
        if iteration == 12 || high < 1e-14 {
            return Some(high);
        }
        let step = solve(&mut jac, &rhs)?;
        for (v, d) in trend.beta.iter_mut().zip(&step) {
            *v += d;
        }
        for (term, h) in terms.iter_mut().zip(step[m..].as_chunks::<3>().0) {
            term.gain += h[0];
            term.bias = wrap(term.bias + h[1]);
            term.rate += h[2];
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64], mut trend: Trend, bank: &[Axis], mut phase: Vec<Phasor>) -> Option<Expr> {
    let mut terms = Vec::with_capacity(MAX_TERMS);
    let mut scale = trend.gain;
    let mut residual = vec![0.; y.len()];
    for _ in 0..MAX_TERMS {
        let wave = line(&phase, bank, &terms, scale)?;
        terms.push(wave);
        let mut candidate = terms.clone();
        let mut drift = trend.clone();
        if fit(x, y, &mut drift, &mut candidate, false).is_some_and(|e| e < 1e-8)
            && let Some(law) = drift.signed(x, y, |num| Expr::sum(candidate.iter().map(|t| t.expression(num))))
        {
            return Some(law);
        }
        if terms.len() == MAX_TERMS {
            break;
        }
        fit(x, y, &mut trend, &mut terms, true)?;
        for (i, r) in residual.iter_mut().enumerate() {
            *r = y[i] - trend.at(x.row(i)) - terms.iter().map(|t| t.gain * t.angle(x, i).tan()).sum::<f64>();
        }
        scale = median(&residual.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if !(scale > 1e-10 * trend.gain && scale < trend.gain) {
            break;
        }
        for (p, r) in phase.iter_mut().zip(&residual) {
            *p = super::phasor(*r / scale);
        }
    }
    None
}
