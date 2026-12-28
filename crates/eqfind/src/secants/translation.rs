//! A translation of a sinusoid stays in the same two-dimensional space.
//! Eliminate that space, an affine function, and their coefficients before
//! searching for a phase hidden inside a nonlinear link.

use super::{Columns, Expr, Link, Mat, N, Search, Trace, constant, dot, from_fn, lstsq_gelsy};
use std::f64::consts::TAU;

struct Rotation {
    basis: [Trace; 4],
    sin: Trace,
    cos: Trace,
    weight: Trace,
}

fn reject(v: &mut Trace, basis: &[Trace]) {
    for q in basis {
        let c = dot(v, q);
        for (u, a) in v.iter_mut().zip(q) {
            *u -= c * a;
        }
    }
}

impl Rotation {
    fn new(t: Trace, y: Trace, numerator: bool) -> Option<Self> {
        let sin = t.map(f64::sin);
        let cos = t.map(f64::cos);
        let mut basis = [[1.; N], t, sin, cos];
        for i in 0..basis.len() {
            let (done, rest) = basis.split_at_mut(i);
            let v = &mut rest[0];
            if numerator {
                for (u, &b) in v.iter_mut().zip(&y) {
                    *u *= b;
                }
            }
            let initial = dot(v, v);
            for _ in 0..2 {
                reject(v, done);
            }
            let scale = dot(v, v).sqrt();
            if !(scale > 1e-12 * initial.sqrt()) {
                return None;
            }
            for t in v {
                *t /= scale;
            }
        }
        Some(Self { basis, sin, cos, weight: if numerator { [1.; N] } else { y } })
    }

    fn locate(&self, link: Link, mut phase: f64) -> Option<f64> {
        let mut best = f64::INFINITY;
        let mut last = phase;
        for _ in 0..18 {
            let (s, c) = phase.sin_cos();
            let mut r = [0.; N];
            let mut jac = [0.; N];
            for i in 0..N {
                let a = c * self.sin[i] + s * self.cos[i];
                let (v, d) = jet(link, a);
                r[i] = v * self.weight[i];
                jac[i] = d * (c * self.cos[i] - s * self.sin[i]) * self.weight[i];
            }
            let scale = dot(&r, &r);
            reject(&mut r, &self.basis);
            reject(&mut jac, &self.basis);
            let loss = dot(&r, &r);
            if !scale.is_normal() {
                return None;
            }
            if loss < 1e-26 * scale {
                return Some(phase);
            }
            if loss >= best {
                phase = last.midpoint(phase);
                if phase == last {
                    return None;
                }
                continue;
            }
            last = phase;
            best = loss;
            let step = dot(&r, &jac) / dot(&jac, &jac);
            if !step.is_finite() || step.abs() > 0.75 {
                return None;
            }
            phase -= step;
        }
        None
    }
}

fn jet(f: Link, v: f64) -> (f64, f64) {
    match f {
        Link::Log => (v.abs().ln(), v.recip()),
        Link::Root => (v.sqrt(), 0.5 / v.sqrt()),
        Link::Exp => {
            let w = v.exp();
            (w, w)
        }
        Link::Power(-1) => (v.recip(), -1. / (v * v)),
        Link::Sin => v.sin_cos(),
        Link::Cos => {
            let (s, c) = v.sin_cos();
            (c, -s)
        }
        _ => unreachable!(),
    }
}

fn fit(search: &Search, axis: usize, link: Link, numerator: bool, phase: f64) -> Option<Expr> {
    let x = search.x.col(axis);
    let mut rhs = vec![0.; x.len()];
    let mut h = Mat::zeros(x.len(), 4);
    for (i, &v) in x.iter().enumerate() {
        let (s, c) = (v + phase).sin_cos();
        let base = if numerator { search.y[i] } else { 1. };
        let w = if numerator { 1. } else { search.y[i] };
        h.row_mut(i).copy_from_slice(&[base, base * v, base * s, base * c]);
        rhs[i] = w * jet(link, s).0;
    }
    if !rhs.iter().all(|v| v.is_finite()) || !h.is_finite() {
        return None;
    }
    let beta = lstsq_gelsy(&h, &rhs, Some(1e-13)).ok()?;
    if beta.rank < 4 || !beta.x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let cols = Columns::new(search.x);
    for snap in [true, false] {
        let mut b: [f64; 4] = beta.x.as_slice().try_into().ok()?;
        let mut t = phase;
        let mut active = Vec::new();
        for (j, a) in b.iter_mut().enumerate() {
            if snap && (*a - a.round()).abs() < 1e-4 * (1. + a.abs()) {
                *a = a.round();
            } else {
                active.push(j);
            }
        }
        let mut jac = Mat::zeros(x.len(), active.len() + 1);
        for _ in 0..5 {
            for (i, &v) in x.iter().enumerate() {
                let (s, c) = (v + t).sin_cos();
                let (f, df) = jet(link, s);
                let base = if numerator { search.y[i] } else { 1. };
                let w = if numerator { 1. } else { search.y[i] };
                rhs[i] = w * f - base * (b[0] + b[1] * v + b[2] * s + b[3] * c);
                jac[(i, 0)] = base * (b[2] * c - b[3] * s) - w * df * c;
                for (j, &k) in active.iter().enumerate() {
                    jac[(i, j + 1)] = base * [1., v, s, c][k];
                }
            }
            if !jac.is_finite() || !rhs.iter().all(|v| v.is_finite()) {
                break;
            }
            let step = lstsq_gelsy(&jac, &rhs, Some(1e-13)).ok()?;
            t += step.x[0];
            for (&j, &v) in active.iter().zip(&step.x[1..]) {
                b[j] += v;
            }
            if step.x[0].abs() < 2e-15 {
                break;
            }
        }
        if !t.is_finite() || !b.iter().all(|v| v.is_finite()) {
            continue;
        }
        let u = Expr::sym(axis);
        let phi = &u + constant(t - TAU * (t / TAU).round());
        let s = phi.sin();
        let poly = constant(b[0]) + constant(b[1]) * u + constant(b[2]) * &s + constant(b[3]) * phi.cos();
        let f = link.apply(s);
        let law = if numerator { f / poly } else { poly / f };
        if search.accept(&law, &cols) {
            return Some(law);
        }
    }
    None
}

pub(super) fn propose(search: &Search, axis: usize, rows: [usize; N]) -> Option<Expr> {
    let x = rows.map(|i| search.x[(i, axis)]);
    let y = from_fn(|j| search.y[rows[j]]);
    for numerator in [true, false] {
        let Some(plane) = Rotation::new(x, y, numerator) else { continue };
        for link in [Link::Log, Link::Root, Link::Power(-1), Link::Exp, Link::Sin, Link::Cos] {
            let mut budget = 2;
            for i in 0..16 {
                let Some(t) = plane.locate(link, i as f64 * TAU / 16.) else { continue };
                if let Some(law) = fit(search, axis, link, numerator, t) {
                    return Some(law);
                }
                budget -= 1;
                if budget == 0 {
                    break;
                }
            }
        }
    }
    None
}
