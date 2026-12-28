//! Sparse rational continuation on nested boxes. A candidate is a relation
//! P(x) - y Q(x) = 0, not an interpolation formula. Its graph must survive
//! withholding the edges, changing the fit box, and an independent audit.
use eqfind_core::linalg::{axpy, dot, mean};
use eqfind_core::{Expr, Mat};

const DIM: usize = 4;
const TERMS: usize = 33;
const WIDTH: usize = 2 * TERMS;
const TOL: f64 = 1e-5;
type Power = [u8; DIM];
type Coeff = [f64; WIDTH];

#[derive(Clone, Copy, Default)]
struct Map {
    center: f64,
    radius: f64,
    log_sign: f64,
}

impl Map {
    fn range(values: impl Iterator<Item = f64>) -> Self {
        let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let center = lo.midpoint(hi);
        Self { center, radius: (hi - center).max(center - lo), log_sign: 0. }
    }

    fn logarithmic(self, values: impl Iterator<Item = f64>) -> Option<Self> {
        let sign = self.center.signum();
        if self.radius < 0.02 * self.center.abs() {
            return None;
        }
        // Do not recover endpoints by center ± radius: that loses the
        // small end altogether for responses spanning many decades.
        let (lo, hi) = values.map(|v| sign * v).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        if lo <= 0. {
            return None;
        }
        let m = Self::range([lo.ln(), hi.ln()].into_iter());
        m.radius.is_normal().then_some(Self { log_sign: sign, ..m })
    }

    fn read(self, v: f64) -> f64 {
        let u = if self.log_sign == 0. { v } else { (v * self.log_sign).ln() };
        (u - self.center) / self.radius
    }

    fn restore(self, z: f64) -> f64 {
        let u = self.center + self.radius * z;
        if self.log_sign == 0. { u } else { self.log_sign * u.exp() }
    }

    fn variable(self, j: usize) -> Expr {
        let x = Expr::sym(j);
        let x = if self.log_sign == 0. {
            x
        } else if self.log_sign > 0. {
            x.log()
        } else {
            (-x).log()
        };
        let delta = x - Expr::float(self.center);
        if self.radius == 1. { delta } else { delta / Expr::float(self.radius) }
    }
}

// Order by distance in marginal ranks to the nearest face. This is invariant
// to the monotone coordinate changes below. Interleave sealed rows across the
// box as well as reserving its most extreme points.
struct Sample {
    rows: Vec<usize>,
    core: usize,
    distinct: usize,
    fit: usize,
    std: f64,
    y: Vec<f64>,
    unit: Map,
}

impl Sample {
    fn new(x: &Mat, y: &[f64]) -> Option<Self> {
        let n = y.len();
        let mut rows: Vec<_> = (0..n).collect();
        let mut depth = vec![n; n];
        for j in 0..x.cols() {
            rows.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]).then(a.cmp(&b)));
            if x[(rows[0], j)] == x[(rows[n - 1], j)] {
                continue;
            }
            for (k, &i) in rows.iter().enumerate() {
                depth[i] = depth[i].min(k).min(n - 1 - k);
            }
        }
        rows.sort_unstable_by_key(|&i| (n - depth[i], i));
        let mut fit = 0;
        for i in 0..n - n / 30 {
            if i % 9 != 0 {
                rows.swap(i, fit);
                fit += 1;
            }
        }
        let unit = Map::range(rows[..fit].iter().map(|&i| y[i]));
        if !unit.radius.is_normal() || unit.radius < 1e-13 * unit.center.abs() {
            return None;
        }
        // Replicates do not buy polynomial degrees of freedom, even when
        // a particular abscissa occurs in every split.
        let core = fit * 9 / 10;
        depth[..core].copy_from_slice(&rows[..core]);
        depth[..core].sort_unstable_by(|&a, &b| x.row(a).partial_cmp(x.row(b)).unwrap());
        let distinct = 1 + depth[..core].windows(2).filter(|pair| x.row(pair[0]) != x.row(pair[1])).count();
        let y: Vec<_> = rows.iter().map(|&i| unit.read(y[i])).collect();
        let m = mean(&y[..fit]);
        let std = (y[..fit].iter().map(|u| (u - m).powi(2)).sum::<f64>() / fit as f64).sqrt();
        Some(Self { rows, core, distinct, fit, std, y, unit })
    }

    fn response(&self, map: Map, z: f64) -> f64 {
        if map.log_sign == 0. { z } else { self.unit.read(map.restore(z)) }
    }
}

// Streaming QR. The nearly dependent pair (x^a, -y*x^a) is precisely
// where useful continuation information lives. Avoid the normal equations.
struct Projection {
    q: Mat,
    r: Vec<Coeff>,
    rhs: Coeff,
    residual: Vec<f64>,
    size: f64,
    width: usize,
}

impl Projection {
    fn new(n: usize) -> Self {
        Self { q: Mat::zeros(WIDTH, n), r: vec![[0.; WIDTH]; WIDTH], rhs: [0.; WIDTH], residual: vec![0.; n], size: 0., width: 0 }
    }

    fn reset(&mut self, z: &[f64]) {
        let n = self.residual.len();
        self.residual.copy_from_slice(&z[..n]);
        self.width = 0;
        self.size = dot(&self.residual, &self.residual);
    }

    fn append(&mut self, power: &[f64], z: &[f64]) -> bool {
        let k = self.width;
        let n = self.residual.len();
        let (basis, trailing) = self.q.as_mut_slice().split_at_mut(k * n);
        let v = &mut trailing[..n];
        if k % 2 == 0 && k != 0 {
            for ((t, &p), &y) in v.iter_mut().zip(power).zip(z) {
                *t = -y * p;
            }
        } else {
            v.copy_from_slice(&power[..n]);
        }
        let col = &mut self.r[k];
        col[..k].fill(0.);
        for _ in 0..2 {
            for (q, c) in basis.chunks_exact(n).zip(&mut col[..k]) {
                let a = dot(q, v);
                *c += a;
                axpy(-a, q, v);
            }
        }
        col[k] = dot(v, v).sqrt();
        if col[k] <= 2e-14 * (n as f64).sqrt() {
            return false;
        }
        let scale = col[k].recip();
        for u in &mut *v {
            *u *= scale;
        }
        let a = dot(v, &self.residual);
        self.rhs[k] = a;
        axpy(-a, v, &mut self.residual);
        self.width += 1;
        true
    }

    fn coefficients(&self) -> Coeff {
        let mut c = [0.; WIDTH];
        c[..self.width].copy_from_slice(&self.rhs[..self.width]);
        for i in (0..self.width).rev() {
            c[i] /= self.r[i][i];
            let a = c[i];
            axpy(-a, &self.r[i][..i], &mut c[..i]);
        }
        // Interleave P and Q, with Q(0) = 1.
        c.copy_within(1..self.width, 2);
        c[1] = 1.;
        c
    }
}

#[derive(Clone, Copy, Default)]
struct Term {
    powers: Power,
    parent: usize,
    axis: usize,
}

type Basis = [Term; TERMS];

// A downward-closed set lets us refine one direction or interaction at a
// time. Keep both residualized columns of each pending monomial, so scoring
// its exact two-column gain only needs a rank-two update after each pivot.
struct Frontier {
    terms: Vec<Term>,
    pairs: Mat,
}

impl Frontier {
    fn new(n: usize, d: usize) -> Self {
        Self { terms: Vec::with_capacity(d * TERMS), pairs: Mat::zeros(d * TERMS, 2 * n) }
    }

    fn advance(&mut self, used: &[Term], basis: &Mat, x: &Mat, z: &[f64], fit: &Projection) -> Option<Term> {
        let n = fit.residual.len();
        let active = self.terms.len();
        let parent = used.len() - 1;
        for axis in 0..x.rows() {
            let mut powers = used[parent].powers;
            powers[axis] += 1;
            let eligible = (0..x.rows()).all(|j| {
                if powers[j] == 0 || j == axis {
                    return true;
                }
                let mut lower = powers;
                lower[j] -= 1;
                used.iter().any(|t| t.powers == lower)
            });
            if eligible {
                let (p, q) = self.pairs.row_mut(self.terms.len()).split_at_mut(n);
                for ((t, &u), &v) in p.iter_mut().zip(basis.row(parent)).zip(x.row(axis)) {
                    *t = u * v;
                }
                for ((t, &u), &y) in q.iter_mut().zip(&*p).zip(z) {
                    *t = -u * y;
                }
                self.terms.push(Term { powers, parent, axis });
            }
        }
        // A zero marginal gain can still open the next even degree on
        // a reflection-symmetric table.
        let mut best = -1.;
        let mut pivot = 0;
        for i in 0..self.terms.len() {
            let (p, q) = self.pairs.row_mut(i).split_at_mut(n);
            let start = if i < active { fit.width - 2 } else { 0 };
            for j in start..fit.width {
                let v = fit.q.row(j);
                axpy(-dot(v, p), v, p);
                axpy(-dot(v, q), v, q);
            }
            let pp = dot(p, p);
            if pp < 1e-26 {
                continue;
            }
            let a = dot(p, &fit.residual);
            let b = dot(q, &fit.residual);
            let pq = dot(p, q);
            let qq = dot(q, q);
            let leak = pq / pp;
            let mut gain = a * a / pp;
            if qq - leak * pq > 1e-13 * qq {
                gain += (b - leak * a).powi(2) / (qq - leak * pq);
            }
            if gain > best {
                best = gain;
                pivot = i;
            }
        }
        if best < 0. {
            return None;
        }
        let term = self.terms.swap_remove(pivot);
        let last = self.terms.len();
        if pivot < last {
            self.pairs.as_mut_slice().copy_within(2 * n * last..2 * n * (last + 1), 2 * n * pivot);
        }
        Some(term)
    }
}

// Bound Q below by its constant minus the l1 norm of its nonconstant
// coefficients. When inconclusive, bisect the most sensitive coordinate,
// translating and scaling coefficients into the two child boxes. Exhausting
// the budget is a rejection, never permission to extrapolate through a pole.
fn positive(terms: &[Term], q: &[f64; TERMS], budget: &mut usize) -> bool {
    let mut norm = 0.;
    let mut sensitivity = [0.; DIM];
    for (t, &a) in terms.iter().zip(q).skip(1) {
        norm += a.abs();
        for (u, &k) in sensitivity.iter_mut().zip(&t.powers) {
            *u += a.abs() * f64::from(k);
        }
    }
    if q[0] > norm + 1e-9 {
        return true;
    }
    if q[0] <= 1e-9 || *budget == 0 {
        return false;
    }
    *budget -= 1;
    let axis = (0..DIM).max_by(|&i, &j| sensitivity[i].total_cmp(&sensitivity[j])).unwrap();
    for sign in [-1., 1.] {
        let mut child = [0.; TERMS];
        for (i, t) in terms.iter().enumerate() {
            let mut p = t.powers;
            let k = p[axis];
            let mut a = q[i] * 0.5_f64.powi(i32::from(k));
            child[i] += a;
            for h in 1..=k {
                p[axis] -= 1;
                a *= sign * f64::from(k - h + 1) / f64::from(h);
                let lower = terms[..i].iter().position(|u| u.powers == p).unwrap();
                child[lower] += a;
            }
        }
        if !positive(terms, &child, budget) {
            return false;
        }
    }
    true
}

fn regular(terms: &[Term], c: &Coeff) -> bool {
    // Include a five-percent margin on each face, not just the observed
    // rows. The lower bound also needs headroom for coefficient roundoff.
    let mut q = [0.; TERMS];
    let mut magnitude = 0.;
    for (i, term) in terms.iter().enumerate() {
        let degree: u8 = term.powers.iter().sum();
        q[i] = c[2 * i + 1] * 1.1_f64.powi(i32::from(degree));
        magnitude += q[i].abs();
    }
    if magnitude > 1e4 {
        return false;
    }
    positive(terms, &q, &mut 32)
}

fn evaluate(c: &Coeff, powers: &[f64]) -> f64 {
    let (mut p, mut q) = (0., 0.);
    for (a, &v) in c.chunks_exact(2).zip(powers) {
        p += a[0] * v;
        q += a[1] * v;
    }
    if q > 1e-9 { p / q } else { f64::NAN }
}

fn error(data: &Sample, map: Map, basis: &Mat, terms: usize, c: &Coeff, rows: std::ops::Range<usize>) -> f64 {
    let mut powers = [0.; TERMS];
    let n = rows.len();
    let mut loss = 0.;
    for i in rows {
        for (v, col) in powers.iter_mut().zip(basis.row_iter().take(terms)) {
            *v = col[i];
        }
        let pred = data.response(map, evaluate(c, &powers[..terms]));
        loss += (pred - data.y[i]).powi(2);
    }
    (loss / n as f64).sqrt() / data.std
}

// Extrapolation is not identified by a low training error. Penalize change
// in the graph on expanded corners and on longer axial rays when the fit
// includes the outer band of observations.
fn drift(data: &Sample, map: Map, terms: &[Term], inner: &Coeff, outer: &Coeff, axes: &[Map]) -> f64 {
    let mut powers = [1.; TERMS];
    let mut worst: f64 = 0.;
    let corners = 1 << axes.len();
    for k in 0..corners + 2 * axes.len() {
        for (i, t) in terms.iter().enumerate().skip(1) {
            let v = if k < corners {
                if (k >> t.axis) & 1 == 0 { -1.15 } else { 1.15 }
            } else if (k - corners) / 2 == t.axis {
                // In the direction of a nearby logarithmic boundary, look
                // at least one decade closer to that boundary.
                let m = axes[t.axis];
                if k % 2 != 0 {
                    1.5
                } else if m.log_sign != 0. && m.radius > 1. {
                    (-1. - std::f64::consts::LN_10 / m.radius).min(-1.5)
                } else {
                    -1.5
                }
            } else {
                0.
            };
            powers[i] = powers[t.parent] * v;
        }
        let a = data.response(map, evaluate(inner, &powers[..terms.len()]));
        let b = data.response(map, evaluate(outer, &powers[..terms.len()]));
        if !(a.abs() < 1e6 && b.abs() < 1e6) {
            return f64::INFINITY;
        }
        let change = (a - b).abs() / (data.std + a.abs().min(b.abs()));
        worst = worst.max(if k < corners { change } else { 0.03 * change });
    }
    worst
}

struct Model {
    score: f64,
    terms: Basis,
    width: usize,
    axes: [Map; DIM],
    link: Map,
    coefficients: Coeff,
}

struct Search {
    x: Mat,
    z: Vec<f64>,
    basis: Mat,
    inner: Projection,
    outer: Projection,
    frontier: Frontier,
    best: Option<Model>,
}

impl Search {
    fn expand(&mut self, k: usize, t: Term) {
        let n = self.x.cols();
        let (before, tail) = self.basis.as_mut_slice().split_at_mut(k * n);
        let parent = &before[t.parent * n..(t.parent + 1) * n];
        for ((u, &a), &b) in tail.iter_mut().zip(parent).zip(self.x.row(t.axis)) {
            *u = a * b;
        }
    }

    fn consider(&mut self, data: &Sample, terms: &Basis, axes: [Map; DIM], link: Map) {
        let width = self.inner.width;
        let n = width / 2 + 1;
        let inner = self.inner.coefficients();
        let edge = error(data, link, &self.basis, n, &inner, data.core..data.fit);
        if !edge.is_finite() || edge > TOL || !regular(&terms[..n], &inner) {
            return;
        }
        while self.outer.width < width {
            if !self.outer.append(self.basis.row(self.outer.width.div_ceil(2)), &self.z) {
                return;
            }
        }
        let outer = self.outer.coefficients();
        if !regular(&terms[..n], &outer) {
            return;
        }
        let loss = error(data, link, &self.basis, n, &outer, 0..data.fit);
        if !loss.is_finite() || loss > TOL {
            return;
        }
        let change = drift(data, link, &terms[..n], &inner, &outer, &axes[..self.x.rows()]);
        if change > 0.002 {
            return;
        }
        let mut risk = loss.max(0.2 * edge).max(0.01 * change);
        // On wide log axes a modest displacement in the original units
        // reaches zero. Demand much stronger evidence to use that chart.
        if terms[1..n].iter().any(|t| axes[t.axis].log_sign != 0. && axes[t.axis].radius > 1.) {
            risk *= 100.;
            if risk > TOL {
                return;
            }
        }
        let score = risk.max(2e-13) * 1.08_f64.powi(width as i32);
        if self.best.as_ref().is_none_or(|m| score < m.score) {
            self.best = Some(Model { score, terms: *terms, width, axes, link, coefficients: outer });
        }
    }

    fn follow(&mut self, data: &Sample, axes: [Map; DIM], link: Map) {
        self.frontier.terms.clear();
        self.inner.reset(&self.z);
        self.outer.reset(&self.z);
        if self.inner.size == 0. || !self.inner.append(self.basis.row(0), &self.z) {
            return;
        }
        let mut terms = [Term::default(); TERMS];
        let limit = (data.core / 6).min(if self.x.rows() == 1 { 16 } else { TERMS });
        for k in 1..limit {
            let Some(t) = self.frontier.advance(&terms[..k], &self.basis, &self.x, &self.z, &self.inner) else { break };
            terms[k] = t;
            self.expand(k, t);
            for _ in 0..2 {
                if 2 * (self.inner.width + 1) > data.distinct || !self.inner.append(self.basis.row(k), &self.z) {
                    return;
                }
                let relative = dot(&self.inner.residual, &self.inner.residual) / self.inner.size;
                if relative < 1e-7 {
                    self.consider(data, &terms, axes, link);
                }
                if relative < 1e-29 || (k >= 8 && relative > 0.01) {
                    return;
                }
            }
        }
    }
}

fn horner(order: &[usize], axis: usize, terms: &Basis, c: &[f64], vars: &[Expr]) -> Expr {
    if axis == vars.len() {
        return Expr::float(c[2 * order[0]]);
    }
    let degree = |i: usize| terms[i].powers[axis];
    let mut end = order.len();
    let mut result = Expr::zero();
    for k in (0..=degree(order[end - 1])).rev() {
        let start = order[..end].partition_point(|&i| degree(i) < k);
        result = result * &vars[axis] + horner(&order[start..end], axis + 1, terms, c, vars);
        end = start;
    }
    result
}

impl Model {
    fn expression(mut self, d: usize) -> Expr {
        let n = self.width / 2 + 1;
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by_key(|&i| self.terms[i].powers);
        // Absorb units in the coefficients instead of repeating a division
        // (and a separately rounded center/radius) at every Horner stage.
        for (j, m) in self.axes[..d].iter_mut().enumerate() {
            let degree = self.terms[..n].iter().map(|t| t.powers[j]).max().unwrap();
            if m.radius.log2().abs() * f64::from(degree) < 128. {
                for (pair, t) in self.coefficients.chunks_exact_mut(2).zip(&self.terms[..n]) {
                    let factor = m.radius.powi(-i32::from(t.powers[j]));
                    pair[0] *= factor;
                    pair[1] *= factor;
                }
                m.radius = 1.;
            }
        }
        let vars: Vec<_> = (0..d).map(|j| self.axes[j].variable(j)).collect();
        let p = horner(&order, 0, &self.terms, &self.coefficients, &vars);
        let q = horner(&order, 0, &self.terms, &self.coefficients[1..], &vars);
        let value = Expr::float(self.link.center) + Expr::float(self.link.radius) * p / q;
        if self.link.log_sign == 0. { value } else { Expr::float(self.link.log_sign) * value.exp() }
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(1..=DIM).contains(&d) || n < 48 || n != y.len() {
        return None;
    }
    let data = Sample::new(x, y)?;
    let mut axes = [Map::default(); DIM];
    for (j, m) in axes[..d].iter_mut().enumerate() {
        *m = Map::range(x.col_iter(j));
        if !m.radius.is_normal() {
            return None;
        }
    }
    let mut search = Search {
        x: Mat::zeros(d, data.fit),
        z: vec![0.; data.fit],
        basis: Mat::zeros(TERMS, data.fit),
        inner: Projection::new(data.core),
        outer: Projection::new(data.fit),
        frontier: Frontier::new(data.core, d),
        best: None,
    };
    search.basis.row_mut(0).fill(1.);
    let log_y = data.unit.logarithmic(data.rows[..data.fit].iter().map(|&i| y[i]));
    for pass in 0..3 {
        if pass > 0 {
            let mut changed = false;
            for (j, m) in axes[..d].iter_mut().enumerate() {
                // Change only the axes whose origin is safely outside the
                // box first, then consider the wider logarithmic charts.
                if m.log_sign == 0.
                    && (pass == 2 || m.center.abs() > 1.3 * m.radius)
                    && let Some(log) = m.logarithmic(x.col_iter(j))
                {
                    *m = log;
                    changed = true;
                }
            }
            if !changed {
                continue;
            }
        }
        for (j, m) in axes[..d].iter().enumerate() {
            for (t, &i) in search.x.row_mut(j).iter_mut().zip(&data.rows) {
                *t = m.read(x[(i, j)]);
            }
        }
        for link in std::iter::once(data.unit).chain(log_y) {
            if search.best.as_ref().is_some_and(|m| m.width == 2 && m.score < 3e-13) {
                break;
            }
            for (t, &i) in search.z.iter_mut().zip(&data.rows) {
                *t = link.read(y[i]);
            }
            search.follow(&data, axes, link);
        }
    }
    let model = search.best?;
    let law = model.expression(d);
    let predicted = eqfind_core::values(&law, x);
    let mut loss = [0.; 2];
    for (k, &i) in data.rows.iter().enumerate() {
        let err = (data.unit.read(predicted[i]) - data.y[k]) / data.std;
        if !err.is_finite() || err.abs() > 8. * TOL {
            return None;
        }
        loss[usize::from(k >= data.fit)] += err * err;
    }
    (loss[0] <= data.fit as f64 * TOL * TOL && loss[1] <= (n - data.fit) as f64 * TOL * TOL).then_some(law)
}

pub(super) fn improve(x: &Mat, y: &[f64], base: &Expr) -> Option<Expr> {
    if x.cols() > DIM || y.len() < 96 {
        return None;
    }
    let prior = eqfind_core::check::fvu(&eqfind_core::values(base, x), y).unwrap_or(f64::INFINITY);
    if prior <= 1e-16 {
        return None;
    }
    let (panel, target) = crate::blocks::calibration(x, y);
    let law = propose(&panel, &target)?;
    let prediction = eqfind_core::values(&law, x);
    let bound = 8. * TOL * eqfind_core::linalg::std(y);
    (eqfind_core::check::fvu(&prediction, y)? <= (0.01 * prior).min(TOL * TOL) && prediction.iter().zip(y).all(|(p, t)| (p - t).abs() <= bound)).then_some(law)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};

    fn sequence(i: usize, base: usize) -> f64 {
        let mut k = i + 1;
        let mut u = 0.;
        let mut w = 1.;
        while k != 0 {
            w /= base as f64;
            u += w * (k % base) as f64;
            k /= base;
        }
        2. * u - 1.
    }

    #[test]
    fn extends_unequal_units_on_displaced_boxes_in_either_column_order() {
        for order in [[0, 1, 2], [2, 0, 1]] {
            let panel = |n, shift: f64| {
                let mut y = Vec::with_capacity(n);
                let x = Mat::from_fn(n, 3, |i, j| {
                    let a = sequence(i, 2) + shift;
                    let b = sequence(i, 3) - shift;
                    let c = sequence(i, 5);
                    if j == 0 {
                        y.push(((0.4 * a + 0.08 * a * c) / (1. + 0.25 * b)).exp());
                    }
                    [5.4e5 + a, (2. + b) * 1e-8, c][order[j]]
                });
                (x, y)
            };
            let (x, y) = panel(320, 0.);
            let law = propose(&x, &y).unwrap();
            let (x, y) = panel(128, 0.65);
            assert!(fvu(&values(&law, &x), &y).unwrap() < 1e-14);
        }
    }

    #[test]
    fn predicts_an_unseen_analytic_flank_near_a_singularity() {
        let panel = |lo, hi, n| {
            let x = Mat::from_fn(n, 1, |i, _| lo + (hi - lo) * (sequence(i, 2) + 1.) * 0.5);
            let y = x.col_iter(0).map(|u| (u + 0.2).ln() + (0.6 * u).cos()).collect::<Vec<_>>();
            (x, y)
        };
        let (x, y) = panel(0.25, 1.8, 320);
        let law = propose(&x, &y).unwrap();
        let (x, y) = panel(0.1, 0.25, 80);
        assert!(fvu(&values(&law, &x), &y).unwrap() < 1e-10);
    }

    #[test]
    fn rejects_a_wrong_sign_at_an_unseen_edge() {
        let x = Mat::from_fn(256, 1, |i, _| i as f64 / 256.);
        let mut y = x.col_iter(0).map(|u| (5. * u).exp()).collect::<Vec<_>>();
        y[255] = -y[255];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn catches_an_interior_pole_with_positive_endpoints() {
        let mut terms = [Term::default(); 3];
        terms[1].powers[0] = 1;
        terms[2].powers[0] = 2;
        let mut q = [0.; TERMS];
        q[..3].copy_from_slice(&[0.49 - 1e-5, -1.4, 1.]);
        assert!(!positive(&terms, &q, &mut 32));
        q[0] = 0.49 + 1e-5;
        assert!(positive(&terms, &q, &mut 32));
    }

    #[test]
    fn repeated_abscissas_do_not_validate_an_interpolant() {
        let x = Mat::from_fn(160, 1, |i, _| (i % 5) as f64);
        let y = x.col_iter(0).map(|u| 3. + u + (0.9 * u).cos()).collect::<Vec<_>>();
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn extends_a_nonrational_interaction_into_unseen_corners() {
        let panel = |n, corners: bool| {
            let x = Mat::from_fn(n, 2, |i, j| {
                let u = sequence(i, 2 + j);
                if corners { u.signum() * (1.01 + 0.19 * u.abs()) } else { u }
            });
            let y = x.row_iter().map(|r| (2.5 + r[0] - 0.4 * r[1]).ln() + (0.25 * r[1]).exp() * (0.6 * r[0] + 0.1 * r[1]).cos()).collect::<Vec<_>>();
            (x, y)
        };
        let (x, y) = panel(384, false);
        let law = propose(&x, &y).unwrap();
        let (x, y) = panel(192, true);
        assert!(fvu(&values(&law, &x), &y).unwrap() < 1e-10);
    }
}
