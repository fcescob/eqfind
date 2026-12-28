use std::cell::RefCell;
use std::f64::consts::PI;
use std::ops::Range;

use eqfind_core::Mat;
use eqfind_core::linalg::{axpy, dot, lstsq, lstsq_gelsy, pairwise_sum, ptp, svd};
use eqfind_optimize::{LeastsqOptions, TryLeastsqError, try_leastsq};

use crate::support::{Fpe, argsort, finite};
use crate::tree::{Choices, Ratio, Tape};

pub(crate) struct Abort;

pub(crate) struct Best {
    pub p: Vec<f64>,
    pub weights: Vec<f64>,
    pub intercept: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Elimination {
    Singular,
    Orthogonal,
}

pub(crate) struct Projection<'t, 'a> {
    elimination: Elimination,
    tape: &'t mut Tape<'a>,
    target: &'t [f64],
    design: Mat,
    scale: Vec<f64>,
    mean: Vec<f64>,
    basis: Mat,
    rank: usize,
    pinv: Mat,
    order: Vec<usize>,
    fixed: usize,
    loaded: bool,
    triangle: Mat,
    orthogonal: bool,
    rest: Vec<f64>,
    along: Vec<f64>,
    settled: bool,
    beta: Vec<f64>,
    r: Vec<f64>,
    p: Vec<f64>,
    pub best: Option<Best>,
    pub loss: f64,
    calls: usize,
    indices: Vec<usize>,
    owners: Vec<usize>,
    work: Vec<f64>,
    last: Vec<f64>,
    current: bool,
}

fn frequencies(sine: bool, factors: &[Vec<f64>], target: &[f64]) -> Result<Vec<Vec<f64>>, Fpe> {
    let n = target.len();
    let widths: Vec<f64> = factors.iter().map(|x| ptp(x)).collect();
    if widths.contains(&0.) {
        return Ok(Vec::new());
    }
    let grid: Vec<Vec<f64>> = if factors.len() == 1 {
        (1..(n / 2).min(25)).map(|k| vec![k as f64]).collect()
    } else {
        (0..7).flat_map(|i| (-6..7).map(move |j| vec![f64::from(i), f64::from(j)])).skip(7).collect()
    };
    let rates: Vec<f64> = widths.iter().map(|w| PI / w).collect();
    finite(&rates)?;
    let (mut sin, mut cos, mut angle) = (vec![0.; n], vec![0.; n], vec![0.; n]);
    let (mut scores, mut choices) = (Vec::with_capacity(grid.len()), Vec::with_capacity(grid.len()));
    for point in &grid {
        let w: Vec<f64> = point.iter().zip(&rates).map(|(g, rate)| g * rate).collect();
        angle.fill(0.);
        for (wi, factor) in w.iter().zip(factors) {
            axpy(*wi, factor, &mut angle);
        }
        finite(&angle)?;
        for ((s, c), a) in sin.iter_mut().zip(&mut cos).zip(&angle) {
            (*s, *c) = a.sin_cos();
        }
        let (ms, mc) = (pairwise_sum(&sin) / n as f64, pairwise_sum(&cos) / n as f64);
        for (s, c) in sin.iter_mut().zip(&mut cos) {
            *s -= ms;
            *c -= mc;
        }
        let (ss, cc, sc) = (dot(&sin, &sin), dot(&cos, &cos), dot(&sin, &cos));
        let (sy, cy) = (dot(&sin, target), dot(&cos, target));
        let det = ss * cc - sc * sc;
        let good = det > 1e-10 * ss * cc;
        let u = if good { (cc * sy - sc * cy) / det } else { 0. };
        let v = if good { (ss * cy - sc * sy) / det } else { 0. };
        let phase = if sine { v.atan2(u) } else { (-u).atan2(v) };
        let mut choice = w;
        choice.push(phase);
        scores.push(-(u * sy + v * cy));
        choices.push(choice);
    }
    finite(&scores)?;
    Ok(argsort(&scores).into_iter().take(3).map(|i| std::mem::take(&mut choices[i])).collect())
}

fn rational_seed(tape: &Tape<'_>, target: &[f64], ratio: &Ratio, elimination: Elimination) -> Option<Vec<f64>> {
    let n = target.len();
    let column = |node: usize| {
        let mut out = vec![0.; n];
        tape.read(node, &mut out);
        out
    };
    let times = |a: &[f64], b: &[f64]| {
        let out: Vec<f64> = a.iter().zip(b).map(|(x, y)| x * y).collect();
        finite(&out).ok().map(|()| out)
    };
    let d = column(ratio.denominator);
    let h: Vec<Vec<f64>> = ratio.basis.iter().map(|&(_, factor)| factor.map_or_else(|| vec![1.; n], column)).collect();
    let mut q = vec![vec![1.; n]];
    q.extend(tape.roots.iter().enumerate().filter(|&(i, _)| i != ratio.owner).map(|(_, &root)| column(root)));
    if q.len() * (1 + h.len()) + h.len() + 1 >= n / 2 {
        return None;
    }
    let mut columns = vec![times(&column(tape.roots[ratio.owner]), &d)?];
    for v in &q {
        for u in std::iter::once(&d).chain(&h) {
            columns.push(times(v, u)?);
        }
    }
    let negative: Vec<f64> = target.iter().map(|t| -t).collect();
    for u in &h {
        columns.push(times(&negative, u)?);
    }
    let mut scales = Vec::with_capacity(columns.len());
    for column in &mut columns {
        let peak = column.iter().fold(0., |m: f64, x| m.max(x.abs()));
        let scale = if peak == 0. { 1. } else { peak };
        column.iter_mut().for_each(|x| *x /= scale);
        scales.push(scale);
    }
    let solve = if elimination == Elimination::Orthogonal { lstsq_gelsy } else { lstsq };
    let fit = solve(&Mat::from_cols(&columns), &times(target, &d)?, Some(1e-11)).ok()?;
    let tail = columns.len() - h.len();
    let moved: Vec<f64> = ratio.basis.iter().zip(tail..).map(|(&(knob, _), at)| tape.parameter_value(knob) + fit.x[at] / scales[at]).collect();
    finite(&moved).ok().map(|()| moved)
}

fn project(basis: &Mat, rows: Range<usize>, v: &mut [f64], along: &mut [f64]) {
    along[rows.clone()].fill(0.);
    for _ in 0..2 {
        for i in rows.clone() {
            let c = dot(basis.row(i), v);
            axpy(-c, basis.row(i), v);
            along[i] += c;
        }
    }
}

impl<'t, 'a> Projection<'t, 'a> {
    pub(crate) fn new(tape: &'t mut Tape<'a>, target: &'t [f64], elimination: Elimination) -> Self {
        let (k, n) = (tape.roots.len(), target.len());
        let p = (0..tape.params.len()).map(|i| tape.parameter_value(i)).collect();
        let (mut order, moving): (Vec<_>, Vec<_>) = (0..k).partition(|&j| !tape.moves(tape.roots[j]));
        let fixed = order.len();
        order.extend(moving);
        tape.rounded = elimination == Elimination::Orthogonal;
        Projection {
            elimination,
            tape,
            target,
            design: Mat::zeros(k, n),
            scale: vec![1.; k],
            mean: vec![0.; k],
            basis: Mat::zeros(0, n),
            rank: 0,
            pinv: Mat::zeros(k, n),
            order,
            fixed,
            loaded: false,
            triangle: Mat::zeros(k, k),
            orthogonal: false,
            rest: Vec::new(),
            along: vec![0.; k],
            settled: false,
            beta: vec![0.; k],
            r: vec![0.; n],
            p,
            best: None,
            loss: f64::INFINITY,
            calls: 0,
            indices: Vec::new(),
            owners: Vec::new(),
            work: vec![0.; n],
            last: Vec::new(),
            current: false,
        }
    }

    fn residual(&mut self, p: &[f64]) -> bool {
        self.calls += 1;
        if self.current && self.last.len() == p.len() && self.last.iter().zip(p).all(|(a, b)| a.to_bits() == b.to_bits()) {
            return true;
        }
        self.current = self.project(p);
        if self.current {
            self.last.clear();
            self.last.extend_from_slice(p);
        }
        self.current
    }

    fn project(&mut self, p: &[f64]) -> bool {
        if self.tape.forward(p).is_err() {
            return false;
        }
        let n = self.design.cols();
        for &j in &self.order[if self.loaded { self.fixed } else { 0 }..] {
            let row = self.design.row_mut(j);
            self.tape.read(self.tape.roots[j], row);
            let peak = row.iter().fold(0., |m: f64, x| m.max(x.abs()));
            let scale = if peak == 0. { 1. } else { peak };
            row.iter_mut().for_each(|x| *x /= scale);
            let mean = pairwise_sum(row) / n as f64;
            row.iter_mut().for_each(|x| *x -= mean);
            (self.scale[j], self.mean[j]) = (scale, mean);
        }
        self.loaded = true;
        self.orthogonal = self.elimination == Elimination::Orthogonal && self.orthogonalize();
        if !self.orthogonal && !self.decompose() {
            return false;
        }
        let loss = dot(&self.r, &self.r);
        if !loss.is_finite() {
            return false;
        }
        if loss < self.loss {
            let weights: Vec<f64> = self.beta.iter().zip(&self.scale).map(|(b, s)| b / s).collect();
            let intercept = -dot(&self.mean, &self.beta);
            if finite(&weights).is_err() || !intercept.is_finite() {
                return false;
            }
            self.best = Some(Best { p: p.to_vec(), weights, intercept });
            self.loss = loss;
        }
        true
    }

    fn orthogonalize(&mut self) -> bool {
        let (k, n) = self.design.shape();
        if self.basis.shape() != (k, n) || !self.orthogonal {
            self.basis = Mat::zeros(k, n);
            self.settled = false;
        }
        if !self.settled {
            if !self.span(0..self.fixed) {
                return false;
            }
            self.rest.clear();
            self.rest.extend_from_slice(self.target);
            project(&self.basis, 0..self.fixed, &mut self.rest, &mut self.along);
            self.settled = true;
        }
        if !self.span(self.fixed..k) {
            return false;
        }
        self.rank = k;
        let mut along = self.along.clone();
        self.r.copy_from_slice(&self.rest);
        project(&self.basis, self.fixed..k, &mut self.r, &mut along);
        self.r.iter_mut().for_each(|r| *r = -*r);
        for at in (0..k).rev() {
            let (head, tail) = along.split_at_mut(at);
            tail[0] /= self.triangle[(at, at)];
            axpy(-tail[0], &self.triangle.row(at)[..at], head);
            self.beta[self.order[at]] = tail[0];
        }
        true
    }

    fn span(&mut self, places: Range<usize>) -> bool {
        let n = self.design.cols();
        for at in places {
            let (done, rest) = self.basis.as_mut_slice().split_at_mut(at * n);
            let v = &mut rest[..n];
            v.copy_from_slice(self.design.row(self.order[at]));
            let before = dot(v, v);
            let coordinates = self.triangle.row_mut(at);
            coordinates.fill(0.);
            for _ in 0..2 {
                for (c, q) in coordinates.iter_mut().zip(done.chunks_exact(n)) {
                    let along = dot(q, v);
                    axpy(-along, q, v);
                    *c += along;
                }
            }
            let after = dot(v, v);
            if !(after > 1e-14 * before && after.is_normal()) {
                return false;
            }
            let size = after.sqrt();
            v.iter_mut().for_each(|x| *x /= size);
            coordinates[at] = size;
        }
        true
    }

    fn invert(&mut self, root: usize) {
        let k = self.order.len();
        let Some(place) = self.order.iter().position(|&j| j == root) else { return };
        let row = self.pinv.row_mut(root);
        row.fill(0.);
        let mut w = vec![0.; k];
        for i in place..k {
            let known = dot(&self.triangle.row(i)[place..i], &w[place..i]);
            w[i] = (f64::from(i == place) - known) / self.triangle[(i, i)];
            axpy(w[i], self.basis.row(i), row);
        }
    }

    fn decompose(&mut self) -> bool {
        let (k, n) = self.design.shape();
        let Ok(decomposition) = svd(&self.design) else { return false };
        let s = &decomposition.s;
        let rank = s.iter().filter(|v| **v > 1e-11 * s[0]).count();
        self.basis = decomposition.vt;
        self.rank = rank;
        let pinv = self.pinv.as_mut_slice();
        pinv.fill(0.);
        for i in 0..rank {
            let scaled = &mut self.work;
            for (w, u) in scaled.iter_mut().zip(self.basis.row(i)) {
                *w = u / s[i];
            }
            if finite(scaled).is_err() {
                return false;
            }
            for (j, row) in pinv.chunks_exact_mut(n).enumerate() {
                axpy(decomposition.u[(j, i)], scaled, row);
            }
        }
        if finite(pinv).is_err() {
            return false;
        }
        self.r.fill(0.);
        for j in 0..k {
            self.beta[j] = dot(self.pinv.row(j), self.target);
            axpy(self.beta[j], self.design.row(j), &mut self.r);
        }
        for (r, t) in self.r.iter_mut().zip(self.target) {
            *r -= t;
        }
        true
    }

    fn trial(&mut self, values: &[f64]) -> Vec<f64> {
        for (&i, &value) in self.indices.iter().zip(values) {
            self.p[i] = value;
        }
        let p = std::mem::take(&mut self.p);
        let ok = self.residual(&p);
        self.p = p;
        if ok { self.r.clone() } else { vec![2.; self.target.len()] }
    }

    fn jacobian(&mut self) -> Result<Mat, Fpe> {
        self.tape.backward()?;
        let n = self.target.len();
        if self.orthogonal {
            let mut owners = self.owners.clone();
            owners.sort_unstable();
            owners.dedup();
            owners.into_iter().for_each(|root| self.invert(root));
        }
        let mut d = Mat::zeros(self.indices.len(), n);
        for (at, (&index, &owner)) in self.indices.iter().zip(&self.owners).enumerate() {
            let row = d.row_mut(at);
            self.tape.gradient(index, row);
            let scale = self.scale[owner];
            row.iter_mut().for_each(|x| *x /= scale);
            let mean = pairwise_sum(row) / n as f64;
            row.iter_mut().for_each(|x| *x -= mean);
            let correction = dot(row, &self.r);
            let beta = self.beta[owner];
            row.iter_mut().for_each(|x| *x *= beta);
            self.work.fill(0.);
            for i in 0..self.rank {
                let u = self.basis.row(i);
                axpy(dot(row, u), u, &mut self.work);
            }
            for ((x, w), q) in row.iter_mut().zip(&self.work).zip(self.pinv.row(owner)) {
                *x = *x - w - correction * q;
            }
            finite(row)?;
        }
        Ok(d)
    }

    pub(crate) fn solve(&mut self, budget: usize, max_params: usize) -> Result<(), Abort> {
        let p = self.p.clone();
        self.residual(&p);
        if self.loss < 1e-24 || self.p.is_empty() || budget < 2 {
            return Ok(());
        }
        let mut ids: Vec<usize> = (0..self.p.len()).collect();
        ids.sort_by_key(|&i| self.tape.priority[i]);
        ids.truncate(max_params);
        let mut selected = vec![false; self.p.len()];
        for &i in &ids {
            selected[i] = true;
        }
        let mut probes: Vec<(Vec<usize>, Choices)> = Vec::new();
        for ratio in std::mem::take(&mut self.tape.ratios) {
            if ratio.basis.iter().all(|&(knob, _)| selected[knob])
                && let Some(seed) = rational_seed(self.tape, self.target, &ratio, self.elimination)
            {
                probes.push((ratio.basis.iter().map(|b| b.0).collect(), Choices::List(vec![seed])));
            }
        }
        probes.extend(std::mem::take(&mut self.tape.probes).into_iter().rev().map(|probe| (probe.params, probe.choices)));
        for (params, choices) in probes {
            if self.calls >= budget / 3 || self.loss < 1e-24 {
                break;
            }
            if !params.iter().all(|&i| selected[i]) {
                continue;
            }
            let choices = match choices {
                Choices::List(list) => list,
                Choices::Frequencies { sine, factors } => match frequencies(sine, &factors, self.target) {
                    Ok(list) => list,
                    Err(Fpe) => continue,
                },
            };
            let mut start = self.best.as_ref().map_or_else(|| self.p.clone(), |best| best.p.clone());
            for choice in &choices {
                if self.calls >= budget / 3 {
                    break;
                }
                for (&i, &value) in params.iter().zip(choice) {
                    start[i] = value;
                }
                self.residual(&start);
            }
        }
        if self.best.is_none() {
            return Ok(());
        }
        let primary: Vec<usize> = ids.iter().copied().filter(|&i| self.tape.priority[i] < 2).collect();
        let stages = if !primary.is_empty() && primary.len() < ids.len() { vec![(primary, 2), (ids, 1)] } else { vec![(ids, 1)] };
        for (indices, share) in stages {
            if self.loss < 1e-24 || self.calls + 4 > budget || indices.is_empty() {
                break;
            }
            let Some(best) = &self.best else { break };
            self.p.clone_from(&best.p);
            self.owners = indices.iter().map(|&i| self.tape.owners[i]).collect();
            let start: Vec<f64> = indices.iter().map(|&i| self.p[i]).collect();
            self.indices = indices;
            let limit = (budget - self.calls - 2) / share;
            let options = LeastsqOptions { col_deriv: true, ftol: 1e-11, xtol: 1e-12, maxfev: limit.max(1), ..LeastsqOptions::default() };
            let state = RefCell::new(&mut *self);
            let outcome = try_leastsq(|values: &[f64]| Ok(state.borrow_mut().trial(values)), &start, Some(|_: &[f64]| state.borrow_mut().jacobian()), &options);
            match outcome {
                Ok(fit) if fit.cov_x.as_ref().is_some_and(|cov| !cov.is_finite()) => break,
                Ok(_) => {}
                Err(TryLeastsqError::Callback(Fpe)) => break,
                Err(TryLeastsqError::Leastsq(_)) => return Err(Abort),
            }
        }
        Ok(())
    }
}
