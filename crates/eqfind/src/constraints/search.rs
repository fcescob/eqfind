use std::ops::RangeInclusive;

use eqfind_core::linalg::{all_finite, axpy, dot, max_abs, norm};
use eqfind_core::{Mat, Rat};

use super::fractions::{nearest, neighbors};
use super::{Constraint, CrossValidation, FixedDesign, Fold, ValidatedFit, residual};
use crate::profiled::real_roots;

struct Projection<'a> {
    beta: &'a [f64],
    size: Vec<f64>,
    unit: Mat,
    push: Mat,
    residual: Vec<f64>,
}

impl<'a> Projection<'a> {
    fn new(fold: &'a Fold) -> Self {
        let beta = &fold.train.beta;
        let basis = &fold.train.basis;
        let size = basis.row_norms();
        let unit = Mat::from_fn(beta.len(), beta.len(), |i, j| if size[i] == 0. { 0. } else { basis[(i, j)] / size[i] });
        let steps = unit.matmul(&basis.t());
        let push = Mat::from_fn(beta.len(), fold.holdout.rows(), |i, j| dot(steps.row(i), &fold.holdout.row(j)[..beta.len()]));
        let residual = fold.holdout.row_iter().map(|row| residual(row, beta)).collect();
        Self { beta, size, unit, push, residual }
    }

    fn term(&self, i: usize, j: Option<usize>, scale: f64) -> Option<Term> {
        let (si, sj) = (self.size[i], j.map_or(0., |j| self.size[j] * scale));
        let z = si.max(sj);
        if si <= 0. || !z.is_finite() || j.is_some() && sj <= 0. {
            return None;
        }
        let corr = j.map_or(0., |j| dot(self.unit.row(i), self.unit.row(j)));
        if corr.abs() >= 1. - 64. * f64::EPSILON {
            return None;
        }
        let (u, v) = (si / z, sj / z);
        let (p, q) = (self.beta[i] / z, j.map_or(1., |j| self.beta[j]) * scale / z);
        let d = [u * u, -2. * u * v * corr, v * v];
        let mut rows = Vec::with_capacity(self.residual.len());
        for (k, &r) in self.residual.iter().enumerate() {
            let a = self.push[(i, k)] * u;
            let b = j.map_or(0., |j| self.push[(j, k)] * v);
            let row = [r * d[0] - a * p, r * d[1] + a * q + b * p, r * d[2] - b * q];
            if !all_finite(&row) {
                return None;
            }
            rows.push(row);
        }
        Some(Term { d, rows })
    }
}

struct Term {
    d: [f64; 3],
    rows: Vec<[f64; 3]>,
}

impl Term {
    fn loss(&self, powers: &[f64; 3]) -> f64 {
        let d = dot(&self.d, powers);
        if d <= 0. {
            return f64::INFINITY;
        }
        self.rows.iter().map(|row| (dot(row, powers) / d).powi(2)).sum()
    }

    fn derivative(&self) -> [f64; 5] {
        let mut n = [0.; 5];
        for row in &self.rows {
            add_product(&mut n, row, row);
        }
        let mut out = [0.; 5];
        for (i, &a) in n.iter().enumerate() {
            for (j, &b) in self.d.iter().enumerate() {
                if i != 2 * j {
                    out[i + j - 1] += (i as f64 - 2. * j as f64) * a * b;
                }
            }
        }
        out
    }
}

fn add_product(out: &mut [f64], a: &[f64], b: &[f64]) {
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
}

struct Curve {
    scale: f64,
    terms: Vec<Term>,
    fixed: bool,
}

impl Curve {
    fn new(folds: &[Projection<'_>], i: usize, j: Option<usize>) -> Option<Self> {
        let sizes = &folds.first()?.size;
        if i >= sizes.len() || j.is_some_and(|j| j >= sizes.len() || i == j) {
            return None;
        }
        let scale = sizes[i] / j.map_or(1., |j| sizes[j]);
        if !scale.is_finite() || scale <= 0. {
            return None;
        }
        let terms = folds.iter().map(|fold| fold.term(i, j, scale)).collect::<Option<_>>()?;
        Some(Self { scale, terms, fixed: j.is_none() })
    }

    fn loss(&self, t: f64) -> f64 {
        let s = t / self.scale;
        let powers = if s.abs() <= 1. || self.fixed { [1., s, s * s] } else { [s.recip().powi(2), s.recip(), 1.] };
        self.terms.iter().map(|term| term.loss(&powers)).sum()
    }

    fn stationary(&self) -> Vec<f64> {
        if self.fixed {
            let (mut h, mut a) = (0., 0.);
            for term in &self.terms {
                for r in &term.rows {
                    h += r[0] * r[1];
                    a += r[1] * r[1];
                }
            }
            return if a > 0. { vec![-h / a * self.scale] } else { Vec::new() };
        }
        let mut numerator = Vec::new();
        let mut denominator = vec![1.];
        for term in &self.terms {
            let mut square = [0.; 5];
            let mut cube = [0.; 7];
            add_product(&mut square, &term.d, &term.d);
            add_product(&mut cube, &square, &term.d);
            let mut next = vec![0.; denominator.len() + 4];
            add_product(&mut next, &numerator, &cube);
            add_product(&mut next, &denominator, &term.derivative());
            numerator = next;
            let mut common = vec![0.; denominator.len() + 6];
            add_product(&mut common, &denominator, &cube);
            denominator = common;
        }
        let size = max_abs(&numerator);
        if size == 0. || !size.is_finite() {
            return Vec::new();
        }
        for c in &mut numerator {
            *c /= size;
        }
        let mut points = real_roots(&numerator);
        numerator.reverse();
        points.extend(real_roots(&numerator).into_iter().filter(|&s| s != 0.).map(f64::recip));
        for x in &mut points {
            *x *= self.scale;
        }
        points
    }

    fn search(&self, bounds: RangeInclusive<f64>, q: usize, ceiling: Option<f64>, mut visit: impl FnMut(Rat, f64)) {
        let lo = *bounds.start();
        let hi = *bounds.end();
        if q == 0 || !lo.is_finite() || !hi.is_finite() || lo > hi {
            return;
        }
        let mut around = |center, order| {
            let Some(r) = nearest(center, order) else { return false };
            let mut accepted = false;
            for ratio in std::iter::once(r).chain(neighbors(r, order).into_iter().flatten()) {
                let t = ratio.to_f64();
                if bounds.contains(&t) {
                    let loss = self.loss(t);
                    if loss.is_finite() && ceiling.is_none_or(|limit| loss <= limit) {
                        visit(ratio, loss);
                        accepted = true;
                    }
                }
            }
            accepted
        };
        let mid = lo.midpoint(hi);
        if let Some(r) = nearest(mid, q)
            && let Some([l, h]) = neighbors(r, q)
            && l.to_f64() < lo
            && h.to_f64() > hi
        {
            around(mid, q);
            return;
        }
        for x in [lo, hi, mid, 0., -1., 1.].into_iter().chain(self.stationary()) {
            if !bounds.contains(&x) || !around(x, q) || ceiling.is_none() {
                continue;
            }
            let (mut left, mut right) = (0, q);
            while right - left > 1 {
                let order = left + (right - left) / 2;
                if around(x, order) {
                    right = order;
                } else {
                    left = order;
                }
            }
        }
    }
}

impl CrossValidation {
    pub fn select(&self, alternatives: &[Constraint]) -> Option<(Constraint, ValidatedFit)> {
        let folds: Vec<_> = self.folds.iter().map(Projection::new).collect();
        let mut best = None;
        let mut score = f64::INFINITY;
        for &constraint in alternatives {
            let (i, j, t) = constraint.parts();
            if let Some(curve) = Curve::new(&folds, i, j) {
                let loss = curve.loss(t);
                if t.is_finite() && loss < score {
                    best = Some(constraint);
                    score = loss;
                }
            }
        }
        let constraint = best?;
        Some((constraint, self.replay(constraint, score)?))
    }

    pub fn best_tie(&self, i: usize, j: usize, bounds: RangeInclusive<f64>, max_denominator: usize) -> Option<(Rat, ValidatedFit)> {
        self.best(i, Some(j), bounds, max_denominator)
    }

    pub fn best_fixed(&self, i: usize, bounds: RangeInclusive<f64>, max_denominator: usize) -> Option<(Rat, ValidatedFit)> {
        self.best(i, None, bounds, max_denominator)
    }

    fn best(&self, i: usize, j: Option<usize>, bounds: RangeInclusive<f64>, q: usize) -> Option<(Rat, ValidatedFit)> {
        let folds: Vec<_> = self.folds.iter().map(Projection::new).collect();
        let curve = Curve::new(&folds, i, j)?;
        let mut best: Option<(Rat, f64)> = None;
        curve.search(bounds, q, None, |r, score| {
            if best.is_none_or(|(prev, loss)| score < loss || score == loss && complexity(r) < complexity(prev)) {
                best = Some((r, score));
            }
        });
        let (r, score) = best?;
        Some((r, self.replay(Constraint::from_parts(i, j, r.to_f64()), score)?))
    }

    fn replay(&self, constraint: Constraint, predicted: f64) -> Option<ValidatedFit> {
        let (i, j, t) = constraint.parts();
        let mut c = Mat::zeros(1, self.full.beta.len());
        c[(0, i)] = 1.;
        if let Some(j) = j {
            c[(0, j)] = -t;
        }
        let fit = self.solve(&c, &[if j.is_some() { 0. } else { t }])?;
        let scale = self.folds.iter().map(|f| f.holdout.col_iter(c.cols()).map(|y| y * y).sum::<f64>()).sum::<f64>();
        let error = (fit.validation_sse.sqrt() - predicted.sqrt()).abs();
        (error <= 1e-8 * predicted.sqrt() + 1e-11 * scale.sqrt()).then_some(fit)
    }
}

fn complexity(r: Rat) -> (i128, i128) {
    (r.numer().abs().max(r.denom()), r.denom())
}

impl FixedDesign {
    fn restrict(&mut self, constraint: Constraint) -> Option<()> {
        let (i, j, t) = constraint.parts();
        let mut u = self.basis.row(i).to_vec();
        if let Some(j) = j {
            axpy(-t, self.basis.row(j), &mut u);
        }
        let length = norm(&u);
        if !length.is_finite() || length == 0. {
            return None;
        }
        for x in &mut u {
            *x /= length;
        }
        let step = (t * j.map_or(1., |j| self.beta[j]) - self.beta[i]) / length;
        for (k, b) in self.beta.iter_mut().enumerate() {
            let row = self.basis.row_mut(k);
            let v = dot(row, &u);
            *b += v * step;
            axpy(-v, &u, row);
        }
        self.sse += step * step;
        (self.sse.is_finite() && all_finite(&self.beta) && self.basis.is_finite()).then_some(())
    }

    fn enforce(&mut self, chosen: &[Constraint]) {
        for &constraint in chosen.iter().rev() {
            let (i, j, t) = constraint.parts();
            self.beta[i] = t * j.map_or(1., |j| self.beta[j]);
        }
    }
}

impl CrossValidation {
    fn choose(&self, active: &[bool], q: usize, ceiling: f64) -> Option<Constraint> {
        let sizes = self.full.basis.row_norms();
        let folds: Vec<_> = self.folds.iter().map(Projection::new).collect();
        let mut best = None;
        let mut rank = ((i128::MAX, i128::MAX), f64::INFINITY);
        for (i, &free) in active.iter().enumerate() {
            if !free {
                continue;
            }
            let others = active.iter().enumerate().filter_map(|(j, &free)| (free && i != j).then_some(Some(j)));
            for j in std::iter::once(None).chain(others) {
                let pivot = j.map_or(1., |j| self.full.beta[j]);
                let radius = ceiling.sqrt() * (sizes[i] + j.map_or(0., |j| sizes[j]));
                let (lo, hi) = if j.is_none() {
                    (self.full.beta[i] - radius, self.full.beta[i] + radius)
                } else if pivot == 0. {
                    if self.full.beta[i].abs() > radius {
                        continue;
                    }
                    (-1., 1.)
                } else {
                    let center = self.full.beta[i] / pivot;
                    let half = radius / pivot.abs();
                    ((center - half).max(-1.), (center + half).min(1.))
                };
                if lo > hi || !lo.is_finite() || !hi.is_finite() {
                    continue;
                }
                let bounds = lo..=hi;
                let delete_only = q == 0 || rank.0 == (0, 0);
                if delete_only && (j.is_some() || !bounds.contains(&0.)) {
                    continue;
                }
                if !delete_only && nearest(lo.midpoint(hi), q).is_none_or(|r| !bounds.contains(&r.to_f64())) {
                    continue;
                }
                let Some(curve) = Curve::new(&folds, i, j) else { continue };
                let mut consider = |r: Rat, score: f64| {
                    if j.is_some() && r.is_zero() {
                        return;
                    }
                    let priority = (if r.is_zero() { (0, 0) } else { complexity(r) }, score);
                    if score <= ceiling && priority < rank {
                        rank = priority;
                        best = Some(Constraint::from_parts(i, j, r.to_f64()));
                    }
                };
                if delete_only {
                    consider(Rat::ZERO, curve.loss(0.));
                } else {
                    curve.search(bounds, q, Some(ceiling), consider);
                }
            }
        }
        best
    }
}

pub(crate) fn simplify(x: &Mat, y: &[f64], max_denominator: usize) -> Option<Vec<f64>> {
    if !(2..=24).contains(&x.cols()) || x.rows() < 2 * x.cols() {
        return None;
    }
    let mut cv = CrossValidation::new(x, y, 3)?;
    let mut active = vec![true; x.cols() - 1];
    let mut chosen = Vec::new();
    let roundoff = 256. * f64::EPSILON * norm(y);
    let mut ceiling = cv.validation_sse().max(roundoff.powi(2));
    if !ceiling.is_finite() {
        return None;
    }
    while let Some(constraint) = cv.choose(&active, max_denominator, ceiling) {
        active[constraint.parts().0] = false;
        chosen.push(constraint);
        cv.full.restrict(constraint)?;
        cv.full.enforce(&chosen);
        for fold in &mut cv.folds {
            fold.train.restrict(constraint)?;
            fold.train.enforce(&chosen);
        }
        let loss = cv.validation_sse();
        if !loss.is_finite() || loss > ceiling * (1. + 1e-10) {
            return None;
        }
        ceiling = ceiling.min(loss.max(roundoff.powi(2)));
    }
    if chosen.is_empty() {
        return None;
    }
    let actual = x.row_iter().zip(y).map(|(row, &target)| (dot(row, &cv.full.beta) - target).powi(2)).sum::<f64>();
    let expected = cv.full.sse.sqrt();
    ((actual.sqrt() - expected).abs() <= roundoff + 1e-8 * expected).then_some(cv.full.beta)
}
