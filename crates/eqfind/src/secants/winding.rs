//! A two-term phase is a plane even when none of the observed angles is
//! on a known branch. Use three low-winding samples: interpolate the third
//! from two lifted ordinates and reject inconsistent covers before fitting.

use std::array::from_fn;
use std::f64::consts::PI;

use super::{Expr, Link, Mat, constant, fvu};
use eqfind_core::{Columns, check::predict};

const M: usize = 10;
type Sample = [f64; M];

#[derive(Clone, Copy)]
struct Axis {
    id: usize,
    link: Link,
    t: Sample,
}

impl Axis {
    fn expr(self) -> Expr {
        self.link.apply(Expr::sym(self.id))
    }
}

struct Table<'a> {
    x: &'a Mat,
    y: &'a [f64],
    rows: [usize; M],
    angle: Sample,
    axes: Vec<Axis>,
}

#[derive(Clone, Copy)]
struct Carrier {
    first: usize,
    other: Option<Axis>,
    rate: i32,
}

impl Carrier {
    fn expr(self) -> Expr {
        let mut a = Expr::sym(self.first);
        if let Some(b) = self.other {
            a = a * b.expr();
        }
        if self.rate == 0 { a } else { (Expr::int(self.rate.into()) * a).exp() }
    }
}

fn scale(a: f64) -> Expr {
    let e = a.abs().ln().round();
    if e.abs() <= 32. && (e.exp() - a.abs()).abs() < 1e-14 * a.abs() { Expr::int(a.signum() as i128) * Expr::int(e as i128).exp() } else { constant(a) }
}

impl Table<'_> {
    fn refine(&self, first: Expr, second: Expr, turn: f64, mut a: f64, mut b: f64) -> Option<Expr> {
        let columns = Columns::new(self.x);
        let u = predict(&first, &columns)?;
        let v = predict(&second, &columns)?;
        let sine = turn == 0.5;
        let sign = if turn == 1. { -1. } else { 1. };
        for _ in 0..3 {
            let (mut aa, mut ab, mut bb, mut ay, mut by) = (0., 0., 0., 0., 0.);
            for ((&u, &v), &y) in u.iter().zip(&v).zip(self.y) {
                let (s, c) = (a * u + b * v).sin_cos();
                let (p, d) = if sine { (s, c) } else { (c, -s) };
                let r = sign * y - p;
                if r.abs() > 1e-5 {
                    return None;
                }
                let (x, z) = (d * u, d * v);
                aa += x * x;
                ab += x * z;
                bb += z * z;
                ay += x * r;
                by += z * r;
            }
            let det = aa * bb - ab * ab;
            if !(det > 1e-14 * aa * bb && det.is_finite()) {
                return None;
            }
            a += (bb * ay - ab * by) / det;
            b += (aa * by - ab * ay) / det;
        }
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        for f in [scale, Expr::float] {
            let t = f(a) * &first + f(b) * &second;
            let law = if sine {
                t.sin()
            } else if sign > 0. {
                t.cos()
            } else {
                -t.cos()
            };
            if let Some(p) = predict(&law, &columns)
                && fvu(&p, self.y).is_some_and(|s| s <= 1e-22)
                && p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12)
            {
                return Some(law);
            }
        }
        None
    }

    fn planes(&self, carrier: Carrier, u: Sample) -> Option<Expr> {
        if !u.iter().all(|v| (1e-20..1e20).contains(&v.abs())) {
            return None;
        }
        let cost = u.map(f64::abs);
        let mut order = from_fn::<_, M, _>(|i| i);
        order.sort_unstable_by(|&a, &b| cost[a].total_cmp(&cost[b]));
        let i = order[0];
        for z in &self.axes {
            let v = &z.t;
            let Some(&j) = order[1..].iter().find(|&&j| (v[i] - v[j]).abs() > 1e-4 * (v[i].abs() + v[j].abs())) else { continue };
            let j2 = if j == order[1] { 2 } else { 1 };
            let k = order[j2];
            // θ/u is affine in v. Interpolate it in units of π, keeping
            // the unknown signs and integer turns outside the inner loop.
            let w = (v[k] - v[i]) / (v[j] - v[i]);
            let l = (1. - w) * u[k] / u[i];
            let h = w * u[k] / u[j];
            if !(l.abs() + h.abs() < 1e5) {
                continue;
            }
            for turn in [0., 0.5, 1.] {
                let d = self.angle[k];
                let mut right = [0.; 10];
                for (p, r) in right.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let mid = 2. * p as f64 - 4. + turn;
                    *r = [h * (mid + self.angle[j]), h * (mid - self.angle[j])];
                }
                for m in -2..=2 {
                    let mid = 2. * f64::from(m) + turn;
                    for p in [mid + self.angle[i], mid - self.angle[i]] {
                        if turn != 0.5 && p < 0. {
                            continue;
                        }
                        let base = p * l - turn;
                        for (r, &q) in right.iter().enumerate() {
                            let angle = base + q;
                            if ((angle - 2. * (0.5 * angle).round()).abs() - d).abs() > 1e-9 {
                                continue;
                            }
                            let q = 2. * (r / 2) as f64 - 4. + turn + if r % 2 == 0 { self.angle[j] } else { -self.angle[j] };
                            let b = (q / u[j] - p / u[i]) / (v[j] - v[i]);
                            let a = p / u[i] - b * v[i];
                            if !order.iter().all(|&r| {
                                let t = (a + b * v[r]) * u[r] - turn;
                                ((t - 2. * (0.5 * t).round()).abs() - self.angle[r]).abs() < 1e-8
                            }) {
                                continue;
                            }
                            let f = carrier.expr();
                            if let Some(law) = self.refine(f.clone(), f * z.expr(), turn, a * PI, b * PI) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() < 2 || y.len() < 48 || y.iter().any(|t| t.abs() > 1.) {
        return None;
    }
    let mut usable = y.iter().enumerate().filter(|(_, t)| (1e-5..0.99).contains(&t.abs()));
    let mut rows = [0; M];
    for i in &mut rows {
        *i = usable.next()?.0;
    }
    let mut axes = Vec::new();
    for id in 0..x.cols() {
        let t = rows.map(|r| x[(r, id)]);
        for link in [Link::Power(1), Link::Power(-1), Link::Root, Link::Sin, Link::Cos, Link::Exp, Link::Decay, Link::Log] {
            let a = link.trace(t);
            if a.iter().all(|v| v.is_finite() && v.abs() < 1e20) {
                axes.push(Axis { id, link, t: a });
            }
        }
    }
    let table = Table { x, y, rows, angle: rows.map(|i| y[i].acos() / PI), axes };
    for first in 0..x.cols() {
        let t = table.rows.map(|i| x[(i, first)]);
        for other in std::iter::once(None).chain(table.axes.iter().copied().map(Some)) {
            if other.is_some_and(|a| matches!(a.link, Link::Power(1)) && a.id < first) {
                continue;
            }
            let u = other.map_or(t, |a| from_fn(|k| t[k] * a.t[k]));
            for rate in [0, 1, -1] {
                let v = if rate == 0 { u } else { u.map(|t| (f64::from(rate) * t).exp()) };
                if let Some(law) = table.planes(Carrier { first, other, rate }, v) {
                    return Some(law);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(x: Mat, fresh: Mat, signal: impl Fn(&[f64]) -> f64) {
        let mut y: Vec<_> = x.row_iter().map(&signal).collect();
        let law = propose(&x, &y).unwrap();
        let expected: Vec<_> = fresh.row_iter().map(signal).collect();
        let pred = Columns::new(&fresh).eval(&law);
        assert!(fvu(&pred, &expected).unwrap() < 1e-21, "{law}");
        let saved = eqfind_core::expr::parse(&law.to_string()).unwrap();
        assert_eq!(predict(&saved, &Columns::new(&fresh)).unwrap(), pred);
        let last = y.last_mut().unwrap();
        *last = -*last;
        assert!(propose(&x, &y).is_none());
    }
    #[test]
    fn translated_clocks_with_signed_scales_and_unseen_turns() {
        let mut rng = Generator::new(191);
        let x = Mat::from_vec(192, 5, rng.uniform_vec(-0.9, 1.1, 192 * 5));
        let fresh = Mat::from_vec(128, 5, rng.uniform_vec(-2.2, 2.5, 128 * 5));
        transfer(x, fresh, |r| -((4.8 - 1.6 * r[1].exp()) * (r[4] * r[0].sin()).exp()).sin());
    }

    #[test]
    fn decreasing_translated_clocks_with_inverted_cosine() {
        let mut rng = Generator::new(103);
        let x = Mat::from_vec(256, 4, rng.uniform_vec(-1.3, 0.85, 256 * 4));
        let fresh = Mat::from_vec(96, 4, rng.uniform_vec(-1.6, 1.5, 96 * 4));
        transfer(x, fresh, |r| -((3.17 + 2.43 * (-r[3]).exp()) * (-r[0] * r[2].cos()).exp()).cos());
    }
}
