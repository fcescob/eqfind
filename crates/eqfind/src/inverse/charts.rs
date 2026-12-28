//! One ordered QR for several inverse problems. Its prefixes span a
//! polynomial drift, additive fields, and a denominator lift respectively.
//! Tail energies measure what each extension explains. The same reflectors
//! remove all linear nuisance coefficients from a continuous rate search.

use eqfind_core::constants::coefficient;
use eqfind_core::linalg::{dot, max_abs, mean, ptp};
use eqfind_core::{Expr, Mat};
use eqfind_linalg::QrFactor;

pub(super) struct Scout {
    pub polynomial: f64,
    pub additive: f64,
    pub logarithmic: f64,
    pub squared: f64,
    pub pencil: f64,
    pub candidate: Option<Expr>,
}

fn energy(a: &[f64]) -> f64 {
    dot(a, a)
}

fn number(x: f64) -> Expr {
    coefficient(x).filter(|e| (e.to_f64() - x).abs() <= 1e-12 * x.abs()).unwrap_or_else(|| Expr::float(x))
}

enum Term {
    One,
    Input(usize),
    Product(usize, usize),
    Field(usize, fn(&Expr) -> Expr),
}

impl Term {
    fn expr(&self) -> Expr {
        match *self {
            Self::One => Expr::one(),
            Self::Input(i) => Expr::sym(i),
            Self::Product(i, j) => Expr::sym(i) * Expr::sym(j),
            Self::Field(i, f) => f(&Expr::sym(i)),
        }
    }
}

struct Frame {
    terms: Vec<(Term, f64)>,
    qr: QrFactor,
    polynomial: usize,
}

impl Frame {
    fn new(columns: &[Vec<f64>], y: &[f64]) -> Option<Self> {
        let n = y.len();
        let mut terms = vec![(Term::One, 1.)];
        let mut cols = vec![vec![1.; n]];
        let mut add = |term: Term, mut v: Vec<f64>| {
            let scale = max_abs(&v);
            if scale.is_normal() && v.iter().all(|x| x.is_finite()) && ptp(&v) > 0. {
                v.iter_mut().for_each(|x| *x /= scale);
                terms.push((term, scale));
                cols.push(v);
            }
            terms.len()
        };
        let mut polynomial = 1;
        for (i, a) in columns.iter().enumerate() {
            add(Term::Input(i), a.clone());
            for (j, b) in columns[..=i].iter().enumerate() {
                polynomial = add(Term::Product(i, j), a.iter().zip(b).map(|(u, v)| u * v).collect());
            }
        }
        for (i, v) in columns.iter().enumerate() {
            let mut field = |f: fn(f64) -> f64, expr| add(Term::Field(i, expr), v.iter().copied().map(f).collect());
            field(f64::exp, Expr::exp);
            if v.iter().any(|x| *x < 0.) {
                field(|u| u.abs().ln(), |x| x.abs().log());
                field(|u| u.abs().sqrt(), |x| x.abs().sqrt());
            } else {
                field(f64::ln, Expr::log);
                field(f64::sqrt, Expr::sqrt);
            }
            field(f64::recip, Expr::recip);
            field(f64::sin, Expr::sin);
            field(f64::cos, Expr::cos);
            field(|u| u * u.sin(), |x| x * x.sin());
            field(|u| u * u.cos(), |x| x * x.cos());
        }
        // If the lift would interpolate arbitrary targets it provides no
        // routing evidence. Keep the ordinary inverse search in that case.
        if terms.len() + polynomial >= n {
            return None;
        }
        let center = mean(y);
        for j in 1..polynomial {
            let col = &cols[j];
            let m = mean(col);
            cols.push(col.iter().zip(y).map(|(v, t)| (v - m) * (t - center)).collect());
        }
        let qr = QrFactor::new(&Mat::from_cols(&cols));
        Some(Self { terms, qr, polynomial })
    }

    fn term(&self, i: usize, weight: f64) -> Expr {
        let (term, scale) = &self.terms[i];
        number(weight / scale) * term.expr()
    }

    fn decode(&self, rhs: &mut [f64]) -> Option<Expr> {
        let floor = 1e-11 * max_abs(rhs);
        backsolve(&self.qr, rhs)?;
        Some(Expr::sum((0..self.qr.k()).filter(|&i| rhs[i].abs() > floor).map(|i| self.term(i, rhs[i]))))
    }
}

fn backsolve(qr: &QrFactor, rhs: &mut [f64]) -> Option<()> {
    for i in (0..qr.k()).rev() {
        let col = qr.r_col(i);
        if col[i].abs() < 1e-11 {
            return None;
        }
        let a = rhs[i] / col[i];
        if !a.is_finite() {
            return None;
        }
        rhs[i] = a;
        for (r, c) in rhs[..i].iter_mut().zip(col) {
            *r -= a * c;
        }
    }
    Some(())
}

struct Curve<'a> {
    frame: &'a Frame,
    axis: &'a [f64],
    // Input rate: project exp(a*x) and the response against the same drift.
    // Output rate: exp(a*y) must itself lie in the additive span.
    target: Option<&'a [f64]>,
}

impl Curve<'_> {
    // At small rates the drift absorbs almost all of the exponential. Fit
    // one more tangent step on just the revealed support, using columns of
    // R in place of the original fields. This resolves the gain/rate trade
    // without subtracting nearly equal dense predictions.
    fn finish(&self, wave: &[f64], tangent: &[f64], rate: f64, gain: f64, anchor: f64) -> Option<(Expr, f64, f64)> {
        let qr = &self.frame.qr;
        let mut coeff = match self.target {
            Some(t) => t[..qr.k()].iter().zip(wave).map(|(v, g)| v - gain * g).collect(),
            None => wave[..qr.k()].to_vec(),
        };
        let floor = 1e-8 * max_abs(&coeff);
        backsolve(qr, &mut coeff)?;
        let support: Vec<_> = (0..qr.k()).filter(|&i| coeff[i].abs() > floor).collect();
        let width = support.len();
        let design = Mat::from_fn(wave.len(), width + 1 + usize::from(self.target.is_some()), |i, j| {
            if j < width {
                qr.r_col(support[j]).get(i).copied().unwrap_or(0.)
            } else if j == width {
                tangent[i]
            } else {
                wave[i]
            }
        });
        let fit = QrFactor::new(&design);
        let mut rhs = self.target.unwrap_or(wave).to_vec();
        fit.apply_qt(&mut rhs);
        backsolve(&fit, &mut rhs)?;
        let (rate, scale) = if self.target.is_some() {
            let gain = rhs[width + 1];
            let rate = rate + rhs[width] / gain;
            (rate, gain * (-rate * anchor).exp())
        } else {
            (rate - rhs[width], anchor)
        };
        if !rate.is_finite() || rate == 0. || !scale.is_finite() {
            return None;
        }
        let expr = Expr::sum(support.iter().zip(rhs).map(|(&i, weight)| self.frame.term(i, weight)));
        Some((expr, rate, scale))
    }

    fn solve(&self, wave: &mut [f64], tangent: &mut [f64]) -> Option<(Expr, f64, f64)> {
        let qr = &self.frame.qr;
        let k = qr.k();
        let low = self.axis.iter().copied().fold(f64::INFINITY, f64::min);
        let high = self.axis.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if low == high {
            return None;
        }
        let target = self.target.map(|t| &t[k..]);
        let total = target.map(energy).unwrap_or(1.);
        let mut best = 0.1;
        let mut rate = 0.;
        // Geometric grid in observed e-folds rather than inverse input units.
        for scale in [1., 2., 4., 8., 16., 32., 64.] {
            for sign in [-1., 1.] {
                let a = sign * scale / (high - low);
                let anchor = if a > 0. { high } else { low };
                for (u, x) in wave.iter_mut().zip(self.axis) {
                    *u = (a * (x - anchor)).exp();
                }
                qr.apply_qt(wave);
                let u = &wave[k..];
                let err = match target {
                    Some(t) => 1. - dot(t, u).powi(2) / (total * energy(u)),
                    None => energy(u) / energy(&wave[1..]),
                };
                if err < best {
                    best = err;
                    rate = a;
                }
            }
        }
        if rate == 0. {
            return None;
        }
        let mut last = 1.;
        for _ in 0..16 {
            let anchor = if rate > 0. { high } else { low };
            for ((u, du), x) in wave.iter_mut().zip(tangent.iter_mut()).zip(self.axis) {
                let x = x - anchor;
                *u = (rate * x).exp();
                *du = x * *u;
            }
            qr.apply_qt(wave);
            qr.apply_qt(tangent);
            // Differentiate the normalized direction, not the arbitrary
            // gain. For an output rate, normalize after removing the mean.
            let start = if target.is_some() { k } else { 1 };
            let slope = dot(&wave[start..], &tangent[start..]) / energy(&wave[start..]);
            let (u, du) = (&wave[k..], &mut tangent[k..]);
            for (d, u) in du.iter_mut().zip(u) {
                *d -= slope * u;
            }
            let (err, step, gain) = match target {
                Some(t) => {
                    let gain = dot(t, u) / energy(u);
                    let err = t.iter().zip(u).map(|(a, b)| (a - gain * b).powi(2)).sum::<f64>() / total;
                    (err, dot(t, du) / (gain * energy(du)), gain)
                }
                None => (energy(u) / energy(&wave[1..]), -dot(u, du) / energy(du), 1.),
            };
            // A weak residual can run out of relative precision long before
            // the active chart does. Only the full replay accepts a model.
            if err < 1e-26 || (err < 1e-18 && (err >= last || step.abs() < 1e-12 * rate.abs())) {
                for (d, u) in du.iter_mut().zip(u) {
                    *d += slope * u;
                }
                return self.finish(wave, tangent, rate, gain, anchor);
            }
            if !(err < last && step.is_finite()) {
                break;
            }
            last = err;
            rate += step;
        }
        None
    }
}

impl Scout {
    pub(super) fn analyze(x: &Mat, y: &[f64]) -> Option<Self> {
        let columns = x.columns();
        let mut frame = Frame::new(&columns, y)?;
        let n = y.len();
        let width = frame.terms.len();
        let sign = if y.iter().all(|v| *v >= 0.) {
            1
        } else if y.iter().all(|v| *v <= 0.) {
            -1
        } else {
            0
        };
        let log_ok = !y.contains(&0.);
        let mut raw = y.to_vec();
        frame.qr.apply_qt(&mut raw);
        // Correct for the number of free columns to keep large dictionaries
        // from looking predictive on a completely unrelated response.
        let loss = |v: &[f64], k: usize| (energy(&v[k..]) * (n - 1) as f64 / (energy(&v[1..]) * (n - k) as f64)).sqrt();
        let mut scout = Self {
            polynomial: loss(&raw, frame.polynomial),
            additive: loss(&raw, width),
            logarithmic: 1.,
            squared: 1.,
            pencil: loss(&raw, frame.qr.k()),
            candidate: None,
        };
        frame.qr.truncate(width);
        if scout.additive < 1e-13 {
            scout.candidate = frame.decode(&mut raw);
        }
        let mut rhs = vec![0.; n];
        if log_ok {
            rhs.iter_mut().zip(y).for_each(|(v, t)| *v = t.abs().ln());
            frame.qr.apply_qt(&mut rhs);
            scout.logarithmic = loss(&rhs, width);
            if scout.candidate.is_none() && sign != 0 && scout.logarithmic < 1e-13 {
                scout.candidate = frame.decode(&mut rhs).map(|e| sign * e.exp());
            }
        }
        if sign != 0 {
            rhs.iter_mut().zip(y).for_each(|(v, t)| *v = t * t);
            frame.qr.apply_qt(&mut rhs);
            scout.squared = loss(&rhs, width);
            if scout.candidate.is_none() && scout.squared < 1e-13 {
                scout.candidate = frame.decode(&mut rhs).map(|e| sign * e.sqrt());
            }
        }
        if scout.candidate.is_some() || scout.additive.min(scout.squared).min(scout.logarithmic) > 0.5 {
            return Some(scout);
        }
        let mut dg = vec![0.; n];
        let inverse = Curve { frame: &frame, axis: y, target: None };
        if let Some((e, rate, shift)) = inverse.solve(&mut raw, &mut dg) {
            scout.candidate = Some(e.log() / number(rate) + number(shift));
            return Some(scout);
        }
        frame.qr.truncate(frame.polynomial);
        for (i, error) in [scout.additive, scout.squared, scout.logarithmic].into_iter().enumerate() {
            if error > 0.5 || i == 2 && sign == 0 {
                continue;
            }
            for (v, t) in rhs.iter_mut().zip(y) {
                *v = match i {
                    1 => t * t,
                    2 => t.abs().ln(),
                    _ => *t,
                };
            }
            frame.qr.apply_qt(&mut rhs);
            for (j, col) in columns.iter().enumerate() {
                let curve = Curve { frame: &frame, axis: col, target: Some(&rhs) };
                if let Some((e, rate, gain)) = curve.solve(&mut raw, &mut dg) {
                    let latent = e + number(gain) * (number(rate) * Expr::sym(j)).exp();
                    scout.candidate = Some(match i {
                        1 => sign * latent.sqrt(),
                        2 => sign * latent.exp(),
                        _ => latent,
                    });
                    return Some(scout);
                }
            }
        }
        Some(scout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn weak_exponential_behind_quadratic_drift_preserves_the_negative_root() {
        let samples = Generator::new(521).standard_normal_vec(3 * 192);
        let x = Mat::from_fn(192, 3, |i, j| samples[3 * i + j].tanh());
        let response = |r: &[f64]| -(8. + 2. * r[0] * r[1] + r[0].powi(2) + 3. * (0.2 * r[2]).exp()).sqrt();
        let y: Vec<_> = x.row_iter().map(response).collect();
        let expr = Scout::analyze(&x, &y).unwrap().candidate.unwrap();
        for row in [[-0.7, 0.9, -3.], [1.4, -0.5, 2.5]] {
            assert!((expr.eval_at(&row) - response(&row)).abs() < 1e-10);
        }
    }
}
