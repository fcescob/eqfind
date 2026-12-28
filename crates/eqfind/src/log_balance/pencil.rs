//! In the bounded coordinate s=tanh(r t), a quotient of two exponential
//! polynomials of degree one becomes y(a+b s) = P(x) + Q(x) s. Eliminate
//! the polynomial blocks and one side of the response, then project the
//! rate derivative into the same complement. This avoids exponentiating a
//! large number during fitting, including when P itself is a large trend.
use super::*;
use eqfind_core::Columns;
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::max_abs;

struct Pencil<'a> {
    sample: &'a Sample<'a>,
    y: &'a [f64],
    affine: usize,
    axis: Term,
    t: &'a [f64],
    scale: f64,
}

struct Model {
    rate: f64,
    loss: f64,
    step: f64,
    loaded: bool,
    weights: [f64; WIDTH],
}

impl Pencil<'_> {
    fn estimate(&self, qr: &mut Span, rate: f64) -> Option<Model> {
        let n = qr.n;
        let mut u = [0.; ROWS];
        for (z, &t) in u[..n].iter_mut().zip(self.t) {
            *z = (rate * t).tanh();
        }
        qr.rank = self.affine;
        for j in 0..self.affine {
            let Term(a, b, _) = qr.names[j];
            for ((v, &i), &t) in qr.work().iter_mut().zip(&self.sample.rows).zip(&u) {
                let row = self.sample.x.row(i);
                *v = t * a.value(row, 0.) * b.value(row, 0.);
            }
            qr.insert(Term(a, b, Tilt));
        }
        if qr.rank != 2 * self.affine {
            return None;
        }
        let response = |s: &mut Span, loaded: bool| {
            for ((x, y), &t) in s.work().iter_mut().zip(self.y).zip(&u) {
                *x = if loaded { y * t } else { *y };
            }
            s.project(RHS)
        };
        let a = response(qr, false);
        let b = response(qr, true);
        let loaded = a >= b;
        if a.max(b) < 1e-10 || !a.is_finite() || !b.is_finite() {
            return None;
        }
        if loaded {
            response(qr, false);
        }
        qr.rank += 1;
        let loss = response(qr, loaded);
        if !loss.is_finite() {
            return None;
        }
        let size = qr.scales[qr.rank];
        let mut weights = qr.weights();
        for (v, s) in weights[..qr.rank].iter_mut().zip(&qr.scales) {
            *v *= size / s;
        }
        let mut residual = [0.; ROWS];
        residual[..n].copy_from_slice(qr.work());
        let d = if loaded { 1. } else { -weights[qr.rank - 1] };
        let names = &qr.names[..self.affine];
        let v = &mut qr.q[n * qr.rank..][..n];
        for i in 0..n {
            let row = self.sample.x.row(self.sample.rows[i]);
            let mut delta = d * self.y[i];
            for (j, &Term(f, g, _)) in names.iter().enumerate() {
                delta -= weights[self.affine + j] * f.value(row, 0.) * g.value(row, 0.);
            }
            v[i] = delta * self.t[i] * (1. - u[i] * u[i]);
        }
        let slope = qr.project(RHS) * qr.scales[qr.rank];
        let step = -dot(&residual[..n], qr.work()) * loss * size / slope;
        Some(Model { rate, loss: loss / a.max(b), step, loaded, weights })
    }

    fn emit(&self, qr: &Span, m: &Model) -> Option<Expr> {
        let b = &m.weights;
        let (u, v) = if m.loaded { (-b[2 * self.affine], 1.) } else { (1., -b[2 * self.affine]) };
        let scale = (u + v).abs().max((u - v).abs());
        let clean = |c: f64, s: f64| if c.abs() < 2e-10 * s { 0. } else { c };
        let left = clean((u - v) / scale, 1.);
        let right = clean((u + v) / scale, 1.);
        let exponent = 2. * m.rate / self.scale;
        if !exponent.is_normal() {
            return None;
        }
        let t = self.axis.expr(&Expr::one());
        let size = norm(self.y);
        let mut common = Expr::zero();
        let mut lo = Expr::zero();
        let mut hi = Expr::zero();
        for j in 0..self.affine {
            let x = qr.names[j].expr(&Expr::one());
            let amp = size / qr.scales[j];
            let a = clean((b[j] - b[j + self.affine]) / scale, amp);
            let c = clean((b[j] + b[j + self.affine]) / scale, amp);
            if a == 0. && c == 0. {
                continue;
            }
            // Cancel a common denominator before forming an exponential.
            if (a * right - c * left).abs() <= 2e-10 * a.abs().max(c.abs()) {
                common = common + constant(if left.abs() > right.abs() { a / left } else { c / right }) * x;
            } else {
                lo = lo + constant(a) * &x;
                hi = hi + constant(c) * x;
            }
        }
        if lo.is_zero() && hi.is_zero() {
            return None;
        }
        let law = if m.rate > 280. && self.t.iter().all(|v| *v >= 0.) {
            let e = (constant(-exponent) * t).exp();
            common + (hi + lo * &e) / (constant(right) + constant(left) * e)
        } else {
            let e = (constant(exponent) * t).exp();
            common + (lo + hi * &e) / (constant(left) + constant(right) * e)
        };
        let p = predict(&law, &Columns::new(self.sample.x))?;
        let y = self.sample.y;
        (fvu(&p, y)? <= 1e-22 && p.iter().zip(y).all(|(&x, &t)| x == t || x.signum() == t.signum() && (x - t).abs() <= 1e-10 * t.abs() + 1e-13)).then_some(law)
    }

    fn solve(&self, qr: &mut Span) -> Option<Expr> {
        let mut best = None;
        let mut limit = 0.16;
        for r in [0.125, 0.5, 1., 2., 4., 8., 16., 32.] {
            if let Some(fit) = self.estimate(qr, r)
                && fit.loss < limit
            {
                limit = fit.loss;
                best = Some(fit);
            }
        }
        let mut m = best?;
        for _ in 0..16 {
            if m.loss < 1e-10
                && let Some(law) = self.emit(qr, &m)
            {
                return Some(law);
            }
            if !m.step.is_normal() || m.step.abs() < 1e-15 * m.rate {
                return None;
            }
            let step = m.step.clamp(-0.45 * m.rate, 0.85 * m.rate);
            let next = self.estimate(qr, m.rate + step)?;
            if next.loss > m.loss * 1.25 && m.loss > 1e-10 {
                return None;
            }
            m = next;
        }
        None
    }
}

pub(super) fn project(sample: &Sample, qr: &mut Span, y: &[f64]) -> Option<Expr> {
    let d = sample.x.cols();
    let affine = qr.rank;
    if !(1..=5).contains(&d) || y.len() < 64 || affine < 2 {
        return None;
    }
    let mut t = [0.; ROWS];
    for i in 0..d {
        let axes = std::iter::once(One).chain((0..d).map(Inv)).chain((0..=i).map(X));
        for b in axes {
            if b == Inv(i) {
                continue;
            }
            let axis = Term(X(i), b, Main);
            for (a, &r) in t.iter_mut().zip(&sample.rows) {
                let x = sample.x.row(r);
                *a = x[i] * b.value(x, 0.);
            }
            let scale = max_abs(&t[..y.len()]);
            if !scale.is_normal() {
                continue;
            }
            qr.rank = affine;
            if b != One {
                qr.work().copy_from_slice(&t[..y.len()]);
                qr.insert(axis);
            }
            for a in &mut t[..y.len()] {
                *a /= scale;
            }
            let pencil = Pencil { sample, y, affine: qr.rank, axis, t: &t[..y.len()], scale };
            if let Some(e) = pencil.solve(qr) {
                return Some(e);
            }
        }
    }
    qr.rank = affine;
    None
}
