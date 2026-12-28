use std::sync::OnceLock;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{
    LinAlgError, dot, lstsq, max_abs, mean, median, norm, ptp, qr, qr_complete, solve, solve_triangular_mat, std, svd, svd_full, svdvals,
};
use eqfind_core::{Expr, Mat};
use eqfind_observable::spectrum::{cuts, err, evaluate};
use rayon::prelude::*;

use crate::dense::{Factor, columns_product, rows_product};
use crate::race::{Abandon, race};
use crate::subspace::{Terms, design_row, gradient};
use crate::support::{binomial, col_means, max_nan};

thread_local! {
    static SPARE: std::cell::RefCell<Vec<Vec<f64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn scratch(rows: usize, cols: usize) -> Mat {
    let len = rows * cols;
    let mut data = SPARE
        .with(|spare| {
            let mut spare = spare.borrow_mut();
            let at = spare.iter().position(|v| v.capacity() >= len)?;
            Some(spare.swap_remove(at))
        })
        .unwrap_or_default();
    data.resize(len, 0.);
    Mat::from_vec(rows, cols, data)
}

fn recycle(table: Mat) {
    SPARE.with(|spare| {
        let mut spare = spare.borrow_mut();
        if spare.len() < 12 {
            spare.push(table.into_vec());
        }
    });
}

struct Dictionary {
    q: Mat,
    r: Mat,
}

fn dictionary(z: &Mat, axis: &[usize]) -> Option<Dictionary> {
    let n = z.rows();
    let terms = Terms::new(axis.len(), 2);
    let mut h = Mat::zeros(n, terms.width());
    let mut point = vec![0.; axis.len()];
    for row in 0..n {
        for (p, &i) in point.iter_mut().zip(axis) {
            *p = z[(row, i)];
        }
        design_row(&point, &terms, h.row_mut(row));
    }
    let (q, mut r) = qr(&h);
    let m = r.cols();
    let mut least = f64::INFINITY;
    let mut nan = false;
    for i in 0..m {
        let v = r[(i, i)].abs();
        nan |= v.is_nan();
        least = least.min(v);
    }
    let most = max_abs(r.as_slice());
    if !nan && least <= 1e-10 * most {
        return None;
    }
    let root = (n as f64).sqrt();
    let q = Mat::from_fn(n, m - 1, |i, j| q[(i, j + 1)] * root);
    for v in r.as_mut_slice() {
        *v /= root;
    }
    Some(Dictionary { q, r })
}

fn size(widths: [usize; 2], ranks: [usize; 2], orders: [usize; 2]) -> usize {
    let a = binomial(ranks[0] + orders[0], orders[0]);
    let b = binomial(ranks[1] + orders[1], orders[1]);
    a * b + ranks[0] * (widths[0] - ranks[0]) + ranks[1] * (widths[1] - ranks[1])
}

struct Layout {
    terms: Terms,
    plan: Vec<(usize, usize)>,
    sum: Vec<usize>,
    words: Vec<Vec<usize>>,
}

impl Layout {
    fn new(rank: usize, order: usize) -> Layout {
        let terms = Terms::new(rank, order);
        let all: Vec<Vec<usize>> = (0..=2 * order).flat_map(|k| combinations_with_replacement(rank, k)).collect();
        let find = |word: &[usize]| all.binary_search_by(|w| w.len().cmp(&word.len()).then_with(|| w.as_slice().cmp(word)));
        let plan = all[1..].iter().map(|w| (find(&w[..w.len() - 1]).expect("a prefix is a word"), w[w.len() - 1])).collect();
        let width = terms.width();
        let mut sum = vec![0; width * width];
        let mut merged = Vec::new();
        for i in 0..width {
            for j in 0..width {
                merged.clear();
                merged.extend_from_slice(&all[i]);
                merged.extend_from_slice(&all[j]);
                merged.sort_unstable();
                sum[i * width + j] = find(&merged).expect("a product of two words is a word");
            }
        }
        let words = all[..width].to_vec();
        Layout { terms, plan, sum, words }
    }

    fn width(&self) -> usize {
        self.terms.width()
    }

    fn moments(&self) -> usize {
        self.plan.len() + 1
    }
}

const WIDEST: usize = 14;

fn layout(rank: usize, order: usize) -> &'static Layout {
    static CACHE: [[OnceLock<Layout>; 4]; WIDEST + 1] = [const { [const { OnceLock::new() }; 4] }; WIDEST + 1];
    CACHE[rank][order].get_or_init(|| Layout::new(rank, order))
}

#[derive(Clone)]
struct Profile {
    planes: [Mat; 2],
    orders: [usize; 2],
    bases: [Mat; 2],
    table: Mat,
    partial: Mat,
    factor: Factor,
    residual: Vec<f64>,
    loss: f64,
}

impl Profile {
    fn ranks(&self) -> [usize; 2] {
        [self.planes[0].cols(), self.planes[1].cols()]
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        for table in self.bases.iter_mut().chain([&mut self.partial]) {
            recycle(std::mem::replace(table, Mat::zeros(0, 0)));
        }
    }
}

fn products(a: &Mat, b: &Mat, scale: Option<&[f64]>) -> Mat {
    match b.cols() {
        3 => outer_rows(a, b, scale, 3),
        6 => outer_rows(a, b, scale, 6),
        10 => outer_rows(a, b, scale, 10),
        q => outer_rows(a, b, scale, q),
    }
}

#[inline(always)]
fn outer_rows(a: &Mat, b: &Mat, scale: Option<&[f64]>, q: usize) -> Mat {
    let (n, p) = a.shape();
    let mut out = scratch(n, p * q);
    if q == 0 {
        return out;
    }
    for row in 0..n {
        let (ar, br) = (a.row(row), &b.row(row)[..q]);
        let s = scale.map_or(1., |s| s[row]);
        for (chunk, &av) in out.row_mut(row).chunks_exact_mut(q).zip(ar) {
            let left = s * av;
            for (o, &bv) in chunk.iter_mut().zip(br) {
                *o = left * bv;
            }
        }
    }
    out
}

struct Weights<'a> {
    response: &'a [f64],
    weight: Vec<f64>,
    squared: Vec<f64>,
    target: Vec<f64>,
    norm: f64,
}

impl<'a> Weights<'a> {
    fn new(response: &'a [f64], weight: Vec<f64>) -> Weights<'a> {
        let target: Vec<f64> = weight.iter().zip(response).map(|(w, t)| w * t).collect();
        let norm = dot(&target, &target);
        let squared = weight.iter().map(|w| w * w).collect();
        Weights { response, weight, squared, target, norm }
    }

    fn tempered(response: &'a [f64]) -> Weights<'a> {
        let magnitudes: Vec<f64> = response.iter().map(|v| v.abs()).collect();
        let wide = 4. * median(&magnitudes);
        let spread = if 0.1 > wide { 0.1 } else { wide };
        Weights::new(response, response.iter().map(|v| 1. / 1f64.hypot(v / spread)).collect())
    }

    fn rows(&self) -> usize {
        self.response.len()
    }

    fn gram(&self, u: &Mat, v: &Mat, layouts: [&Layout; 2]) -> Mat {
        let first = monomial_rows(&u.t(), layouts[0], Some(&self.squared));
        let second = monomial_rows(&v.t(), layouts[1], None);
        let moments = rows_product(&first, &second);
        recycle(first);
        recycle(second);
        let mb = layouts[1].moments();
        let (wa, wb) = (layouts[0].width(), layouts[1].width());
        let p = wa * wb;
        let mut gram = Mat::zeros(p, p);
        let data = moments.as_slice();
        for i in 0..wa {
            for k in i..wa {
                let row = &data[layouts[0].sum[i * wa + k] * mb..][..mb];
                for j in 0..wb {
                    let out = &mut gram.row_mut(i * wb + j)[k * wb..(k + 1) * wb];
                    let sums = &layouts[1].sum[j * wb..(j + 1) * wb];
                    for (o, &s) in out.iter_mut().zip(sums) {
                        *o = row[s];
                    }
                }
            }
        }
        gram
    }

    fn moment(&self, bases: [&Mat; 2], v: &[f64]) -> Vec<f64> {
        let n = self.rows();
        let mut left = scratch(n, bases[0].cols());
        for row in 0..n {
            let scale = self.weight[row] * v[row];
            for (o, &a) in left.row_mut(row).iter_mut().zip(bases[0].row(row)) {
                *o = scale * a;
            }
        }
        let out = left.t_matmul(bases[1]).into_vec();
        recycle(left);
        out
    }

    fn residual(&self, first: &Mat, partial: &Mat) -> Vec<f64> {
        (0..self.rows()).map(|row| self.target[row] - self.weight[row] * dot(first.row(row), partial.row(row))).collect()
    }

    fn seed(&self, groups: [&Mat; 2]) -> Result<[Mat; 2], LinAlgError> {
        let n = self.rows();
        let layouts = [layout(groups[0].cols(), 1), layout(groups[1].cols(), 1)];
        let (wa, wb) = (layouts[0].width(), layouts[1].width());
        let bases = [readout_table(groups[0], layouts[0]), readout_table(groups[1], layouts[1])];
        let mut gram = self.gram(groups[0], groups[1], layouts);
        for i in 0..wa * wb {
            gram[(i, i)] += 0.015 * n as f64;
        }
        let factor = Factor::new(gram).ok_or(LinAlgError::NotPositiveDefinite)?;
        let mut coef = self.moment([&bases[0], &bases[1]], &self.target);
        factor.solve(&mut coef);
        let [first, second] = bases;
        recycle(first);
        recycle(second);
        let c = Mat::from_vec(wa, wb, coef);
        let lead = |m: &Mat| -> Result<Mat, LinAlgError> {
            let body = m.slice_rows(1, m.rows());
            let u = svd(&body)?.u;
            let keep: Vec<usize> = (0..u.cols().min(3)).collect();
            Ok(u.select_cols(&keep))
        };
        Ok([lead(&c)?, lead(&c.t())?])
    }

    fn profile(&self, groups: [&Mat; 2], planes: [Mat; 2], orders: [usize; 2], penalty: Option<&[f64]>) -> Option<Profile> {
        let layouts = [layout(planes[0].cols(), orders[0]), layout(planes[1].cols(), orders[1])];
        let (u, v) = (groups[0].matmul(&planes[0]), groups[1].matmul(&planes[1]));
        let (wa, wb) = (layouts[0].width(), layouts[1].width());
        let mut gram = self.gram(&u, &v, layouts);
        if let Some(penalty) = penalty {
            for (i, extra) in penalty.iter().enumerate() {
                gram[(i, i)] += extra;
            }
        }
        let factor = Factor::new(gram)?;
        let bases = [readout_table(&u, layouts[0]), readout_table(&v, layouts[1])];
        let mut fit = Profile { planes, orders, bases, table: Mat::zeros(0, 0), partial: Mat::zeros(0, 0), factor, residual: Vec::new(), loss: 0. };
        let views = [&fit.bases[0], &fit.bases[1]];
        let mut coef = self.moment(views, &self.target);
        fit.factor.solve(&mut coef);
        let contract = |coef: &[f64]| contraction(&fit.bases[1], coef, wa);
        let mut partial = contract(&coef);
        let mut residual = self.residual(&fit.bases[0], &partial);
        let mut loss = dot(&residual, &residual);
        if penalty.is_none() && loss < 1e-10 {
            let mut correction = self.moment(views, &residual);
            fit.factor.solve(&mut correction);
            for (c, d) in coef.iter_mut().zip(&correction) {
                *c += d;
            }
            recycle(partial);
            partial = contract(&coef);
            residual = self.residual(&fit.bases[0], &partial);
            loss = dot(&residual, &residual);
        }
        if let Some(penalty) = penalty {
            loss += coef.iter().zip(penalty).map(|(c, p)| c * (p * c)).sum::<f64>();
        }
        loss /= self.norm;
        fit.partial = partial;
        if !loss.is_finite() {
            return None;
        }
        fit.table = Mat::from_vec(wa, wb, coef);
        fit.residual = residual;
        fit.loss = loss;
        Some(fit)
    }

    fn tangent(&self, groups: [&Mat; 2], fit: &Profile, weighted: bool) -> Tangent {
        let frames = [complement(&fit.planes[0]), complement(&fit.planes[1])];
        let slopes = [slopes(fit, 0), slopes(fit, 1)];
        let fields = [groups[0].matmul(&frames[0]), groups[1].matmul(&frames[1])];
        let split = slopes[0].cols() * fields[0].cols();
        let mut jac = scratch(self.rows(), split + slopes[1].cols() * fields[1].cols());
        for (row, &weight) in self.weight.iter().enumerate() {
            let scale = if weighted { weight } else { 1. };
            let (first, second) = jac.row_mut(row).split_at_mut(split);
            for (side, out) in [first, second].into_iter().enumerate() {
                let field = fields[side].row(row);
                if field.is_empty() {
                    continue;
                }
                for (chunk, &s) in out.chunks_exact_mut(field.len()).zip(slopes[side].row(row)) {
                    let left = scale * s;
                    for (o, &f) in chunk.iter_mut().zip(field) {
                        *o = left * f;
                    }
                }
            }
        }
        Tangent { jac, frames, slopes, fields, split }
    }

    fn tangent_gram(&self, tangent: &Tangent) -> Mat {
        let n = self.rows();
        let total = tangent.jac.cols();
        let mut gram = Mat::zeros(total, total);
        let pair = |i: usize, j: usize, m: usize| {
            let (i, j) = if i <= j { (i, j) } else { (j, i) };
            i * m - i * (i + 1) / 2 + j
        };
        let mut at = 0;
        for side in 0..2 {
            let (s, f) = (&tangent.slopes[side], &tangent.fields[side]);
            let (k, m) = (s.cols(), f.cols());
            let mut left = scratch(n, k * (k + 1) / 2);
            let mut right = scratch(n, m * (m + 1) / 2);
            for (row, &w2) in self.squared.iter().enumerate() {
                let (sr, fr) = (s.row(row), f.row(row));
                let mut out = left.row_mut(row).iter_mut();
                for (a, &sa) in sr.iter().enumerate() {
                    let scaled = w2 * sa;
                    for (&sb, o) in sr[a..].iter().zip(&mut out) {
                        *o = scaled * sb;
                    }
                }
                let mut out = right.row_mut(row).iter_mut();
                for (c, &fc) in fr.iter().enumerate() {
                    for (&fd, o) in fr[c..].iter().zip(&mut out) {
                        *o = fc * fd;
                    }
                }
            }
            let moments = left.t_matmul(&right);
            recycle(left);
            recycle(right);
            for a in 0..k {
                for b in 0..k {
                    let from = moments.row(pair(a, b, k));
                    for c in 0..m {
                        let out = &mut gram.row_mut(at + a * m + c)[at + b * m..at + (b + 1) * m];
                        let start = pair(c, c, m);
                        out[c..].copy_from_slice(&from[start..start + m - c]);
                        for (d, o) in out[..c].iter_mut().enumerate() {
                            *o = from[pair(d, c, m)];
                        }
                    }
                }
            }
            at += k * m;
        }
        columns_product(&tangent.jac, tangent.split, &mut gram);
        for i in 0..tangent.split {
            for j in tangent.split..total {
                gram[(j, i)] = gram[(i, j)];
            }
        }
        gram
    }

    fn optimize(&self, groups: [&Mat; 2], planes: [Mat; 2], orders: [usize; 2], steps: usize, penalty: Option<&[f64]>, abandoned: &Abandon) -> Option<Profile> {
        let ranks = [planes[0].cols(), planes[1].cols()];
        if size([groups[0].cols(), groups[1].cols()], ranks, orders) + 12 > self.rows() {
            return None;
        }
        self.profile(groups, planes, orders, penalty).and_then(|fit| self.descend(groups, std::borrow::Cow::Owned(fit), steps, penalty, abandoned))
    }

    fn refine(&self, groups: [&Mat; 2], fit: &Profile, steps: usize, abandoned: &Abandon) -> Option<Profile> {
        self.descend(groups, std::borrow::Cow::Borrowed(fit), steps, None, abandoned)
    }

    fn descend(
        &self,
        groups: [&Mat; 2],
        mut fit: std::borrow::Cow<'_, Profile>,
        steps: usize,
        penalty: Option<&[f64]>,
        abandoned: &Abandon,
    ) -> Option<Profile> {
        let orders = fit.orders;
        let mut damping: f64 = 0.01;
        for _ in 0..steps {
            if fit.loss < 1e-26 {
                break;
            }
            if abandoned() {
                return None;
            }
            let mut tangent = self.tangent(groups, &fit, true);
            let width = tangent.jac.cols();
            let design = products(&fit.bases[0], &fit.bases[1], Some(&self.weight));
            let mut cross = design.t_matmul(&tangent.jac);
            let mut gram = if penalty.is_none() {
                fit.factor.solve_rows(cross.as_mut_slice(), width);
                let shadow = design.matmul(&cross);
                for (v, s) in tangent.jac.as_mut_slice().iter_mut().zip(shadow.as_slice()) {
                    *v -= s;
                }
                recycle(shadow);
                tangent.jac.gram()
            } else {
                fit.factor.forward_rows(cross.as_mut_slice(), width);
                let mut gram = self.tangent_gram(&tangent);
                let shadow = cross.gram();
                for (g, s) in gram.as_mut_slice().iter_mut().zip(shadow.as_slice()) {
                    *g -= s;
                }
                gram
            };
            recycle(design);
            let rhs = tangent.jac.tmatvec(&fit.residual);
            let diag: Vec<f64> = (0..width).map(|i| gram[(i, i)]).collect();
            let peak = max_nan(&diag);
            let scale = if 1e-14 > peak { 1e-14 } else { peak };
            let mut advanced = false;
            for _ in 0..4 {
                for (i, d) in diag.iter().enumerate() {
                    gram[(i, i)] = d + damping * scale;
                }
                let mut step = solve(&gram, &rhs).ok()?;
                let length = norm(&step);
                let shrink = if length > 1. { length } else { 1. };
                for v in &mut step {
                    *v /= shrink;
                }
                let candidate = self.profile(groups, retract(&fit.planes, &tangent.frames, &step), orders, penalty);
                if let Some(candidate) = candidate
                    && candidate.loss < fit.loss
                {
                    let ratio = candidate.loss / fit.loss;
                    fit = std::borrow::Cow::Owned(candidate);
                    if ratio > 0.9999 {
                        return Some(fit.into_owned());
                    }
                    damping = (damping * if ratio < 0.5 { 0.05 } else { 0.5 }).max(1e-13);
                    advanced = true;
                    break;
                }
                damping = (10. * damping).max(1e-7);
            }
            if !advanced {
                break;
            }
        }
        Some(fit.into_owned())
    }

    fn resize(&self, groups: [&Mat; 2], fit: &Profile, ranks: [usize; 2]) -> Result<[Mat; 2], LinAlgError> {
        let side = |i: usize| -> Result<Mat, LinAlgError> {
            let (q, w, k) = (groups[i], &fit.planes[i], ranks[i]);
            let have = w.cols();
            if k == have {
                return Ok(w.clone());
            }
            if k < have {
                let rotation = svd(&slopes(fit, i))?.vt;
                let keep: Vec<usize> = (0..k).collect();
                return Ok(w.matmul(&rotation.t().select_cols(&keep)));
            }
            let frame = complement(w);
            let degree = fit.orders[i] - 1;
            let base = leading(&fit.bases[i], binomial(have + degree, degree));
            let pull: Vec<f64> = self.weight.iter().zip(&fit.residual).map(|(w, r)| w * r).collect();
            let h = products(&base, &fit.bases[1 - i], Some(&pull));
            let moment = q.matmul(&frame).t_matmul(&h);
            let u = svd_full(&moment)?.u;
            let extra: Vec<usize> = (0..k - have).collect();
            Ok(Mat::hstack(&[w, &frame.matmul(&u.select_cols(&extra))]))
        };
        Ok([side(0)?, side(1)?])
    }

    fn continuation(&self, groups: [&Mat; 2], start: [Mat; 2], orders: [usize; 2], decay: i32, abandoned: &Abandon) -> Option<Profile> {
        let first = metric(layout(start[0].cols(), orders[0]), decay);
        let second = metric(layout(start[1].cols(), orders[1]), decay);
        let n = self.rows() as f64;
        let prior: Vec<f64> = first.iter().flat_map(|a| second.iter().map(move |b| a * b * n)).collect();
        let levels: &[f64] = if decay == 1 { &[1., 0.05, 0.0025] } else { &[0.01, 0.0005] };
        let mut start = start;
        for &level in levels {
            let penalty: Vec<f64> = prior.iter().map(|v| level * v).collect();
            start = self.optimize(groups, start, orders, 10, Some(&penalty), abandoned)?.planes.clone();
        }
        self.optimize(groups, start, orders, 35, None, abandoned)
    }

    fn minimal(&self, groups: [&Mat; 2], fit: Profile, abandoned: &Abandon) -> Result<Option<Profile>, LinAlgError> {
        let n = self.rows();
        let mut ranks = [0; 2];
        let mut degrees = [0; 2];
        for i in 0..2 {
            let a = &fit.bases[i];
            let single = a.matvec(&lstsq(a, self.response, Some(1e-11))?.x);
            let miss: Vec<f64> = self.response.iter().zip(&single).map(|(t, s)| t - s).collect();
            if norm(&miss) <= 1e-8 * (n as f64).sqrt() {
                return Ok(None);
            }
            let s = svdvals(&slopes(&fit, i))?;
            let floor = 1e-9 * if s[0] > 1. { s[0] } else { 1. };
            let k = s.iter().filter(|&&v| v > floor).count();
            if k == 0 {
                return Ok(None);
            }
            ranks[i] = k;
            let table = if i == 0 { fit.table.clone() } else { fit.table.t() };
            let peak = max_abs(table.as_slice());
            let active = (0..table.rows()).rev().find(|&row| max_abs(table.row(row)) > 1e-10 * peak);
            let Some(last) = active else { return Ok(None) };
            let degree = layout(fit.planes[i].cols(), fit.orders[i]).words[last].len();
            if degree == 0 {
                return Ok(None);
            }
            degrees[i] = degree;
        }
        let mut fit = Some(fit);
        if let Some(current) = &fit
            && (degrees != current.orders || ranks != current.ranks())
        {
            let start = self.resize(groups, current, ranks)?;
            fit = self.optimize(groups, start, degrees, 8, None, abandoned);
        }
        if let Some(current) = &fit
            && current.loss > 1e-26
        {
            fit = self.refine(groups, current, 12, abandoned);
        }
        let Some(fit) = fit else { return Ok(None) };
        if fit.loss > 1e-18 {
            return Ok(None);
        }
        let moves = self.tangent(groups, &fit, false);
        let mut tangent = Mat::hstack(&[&products(&fit.bases[0], &fit.bases[1], None), &moves.jac]);
        let lengths = tangent.col_norms();
        if lengths.contains(&0.) {
            return Ok(None);
        }
        for row in 0..tangent.rows() {
            for (v, l) in tangent.row_mut(row).iter_mut().zip(&lengths) {
                *v /= l;
            }
        }
        let singular = svdvals(&tangent)?;
        let margin = singular[singular.len() - 1] / singular[0];
        if margin < 1e-9 {
            return Ok(None);
        }
        Ok(Some(fit))
    }
}

fn slopes(fit: &Profile, i: usize) -> Mat {
    let terms = &layout(fit.planes[i].cols(), fit.orders[i]).terms;
    if i == 0 {
        return gradient(terms, &fit.bases[0], &fit.partial);
    }
    gradient(terms, &fit.bases[1], &fit.bases[0].matmul(&fit.table))
}

fn contraction(second: &Mat, coef: &[f64], width: usize) -> Mat {
    match second.cols() {
        3 => contract_rows(second, coef, width, 3),
        6 => contract_rows(second, coef, width, 6),
        10 => contract_rows(second, coef, width, 10),
        wb => contract_rows(second, coef, width, wb),
    }
}

#[inline(always)]
fn contract_rows(second: &Mat, coef: &[f64], width: usize, wb: usize) -> Mat {
    let mut out = scratch(second.rows(), width);
    for row in 0..second.rows() {
        let b = &second.row(row)[..wb];
        for (o, c) in out.row_mut(row).iter_mut().zip(coef.chunks_exact(wb)) {
            *o = dot(c, b);
        }
    }
    out
}

struct Tangent {
    jac: Mat,
    frames: [Mat; 2],
    slopes: [Mat; 2],
    fields: [Mat; 2],
    split: usize,
}

impl Drop for Tangent {
    fn drop(&mut self) {
        recycle(std::mem::replace(&mut self.jac, Mat::zeros(0, 0)));
    }
}

fn monomial_rows(ut: &Mat, layout: &Layout, first: Option<&[f64]>) -> Mat {
    let n = ut.cols();
    let mut out = scratch(layout.moments(), n);
    let data = out.as_mut_slice();
    match first {
        Some(first) => data[..n].copy_from_slice(first),
        None => data[..n].fill(1.),
    }
    for (i, &(p, j)) in layout.plan.iter().enumerate() {
        let (done, rest) = data.split_at_mut((i + 1) * n);
        let source = &done[p * n..(p + 1) * n];
        for ((o, &s), &z) in rest[..n].iter_mut().zip(source).zip(ut.row(j)) {
            *o = s * z;
        }
    }
    out
}

fn readout_table(u: &Mat, layout: &Layout) -> Mat {
    let mut out = scratch(u.rows(), layout.width());
    for row in 0..u.rows() {
        design_row(u.row(row), &layout.terms, out.row_mut(row));
    }
    out
}

fn leading(table: &Mat, width: usize) -> Mat {
    let mut out = scratch(table.rows(), width);
    for row in 0..table.rows() {
        out.row_mut(row).copy_from_slice(&table.row(row)[..width]);
    }
    out
}

fn complement(w: &Mat) -> Mat {
    let (m, k) = w.shape();
    let q = qr_complete(w).0;
    Mat::from_fn(m, m - k, |i, j| q[(i, j + k)])
}

fn retract(planes: &[Mat; 2], frames: &[Mat; 2], step: &[f64]) -> [Mat; 2] {
    let mut at = 0;
    let mut moved = |i: usize| {
        let (w, frame) = (&planes[i], &frames[i]);
        let (m, k) = w.shape();
        let f = frame.cols();
        let block = &step[at..at + k * f];
        at += k * f;
        let mut next = w.clone();
        for row in 0..m {
            let fr = frame.row(row);
            for j in 0..k {
                next[(row, j)] += dot(fr, &block[j * f..(j + 1) * f]);
            }
        }
        qr(&next).0
    };
    let first = moved(0);
    let second = moved(1);
    [first, second]
}

fn score(groups: [&Mat; 2], fit: &Profile) -> f64 {
    let unknowns = size([groups[0].cols(), groups[1].cols()], fit.ranks(), fit.orders);
    let slack = 1. - unknowns as f64 / fit.residual.len() as f64;
    fit.loss / (slack * slack)
}

fn models(groups: [&Mat; 2], n: usize, deep: bool) -> Vec<([usize; 2], [usize; 2])> {
    let widths = [groups[0].cols(), groups[1].cols()];
    let mut out = Vec::new();
    for k in 1..=3 {
        for r in 1..=3 {
            if size(widths, [k, k], [r, r]) + 12 <= n {
                out.push(([k, k], [r, r]));
            }
        }
    }
    if deep {
        out.push(([2, 3], [3, 2]));
        out.push(([3, 2], [2, 3]));
    }
    out
}

fn factorial(n: usize) -> f64 {
    (1..=n).fold(1., |acc, v| acc * v as f64)
}

fn metric(layout: &Layout, decay: i32) -> Vec<f64> {
    let k = layout.terms.rank;
    layout
        .words
        .iter()
        .map(|w| {
            let multiplicity: f64 = (0..k).map(|j| factorial(w.iter().filter(|&&v| v == j).count())).product();
            (decay as f64).powi(w.len() as i32) * multiplicity / factorial(w.len())
        })
        .collect()
}

fn truncated(seed: &[Mat; 2], ranks: [usize; 2]) -> [Mat; 2] {
    let take = |i: usize| seed[i].select_cols(&(0..ranks[i]).collect::<Vec<_>>());
    [take(0), take(1)]
}

struct Split<'a> {
    x: &'a Mat,
    y: &'a [f64],
    center: &'a [f64],
    scale: &'a [f64],
    unit: f64,
    offset: f64,
    spread: f64,
    axes: &'a [Vec<usize>; 2],
    dictionaries: &'a [Dictionary; 2],
}

impl Split<'_> {
    fn groups(&self) -> [&Mat; 2] {
        [&self.dictionaries[0].q, &self.dictionaries[1].q]
    }

    fn accept(&self, weights: &Weights, fit: Profile, abandoned: &Abandon) -> Result<Option<Expr>, LinAlgError> {
        let Some(fit) = weights.minimal(self.groups(), fit, abandoned)? else { return Ok(None) };
        let (expression, error) = self.decode(&fit)?;
        Ok((error <= 1e-8).then_some(expression))
    }

    fn decode(&self, fit: &Profile) -> Result<(Expr, f64), LinAlgError> {
        let mut coordinates: [Vec<Expr>; 2] = [Vec::new(), Vec::new()];
        for i in 0..2 {
            let axis = &self.axes[i];
            let z: Vec<Expr> = axis.iter().map(|&j| Expr::sym(j) / Expr::float(self.scale[j]) - Expr::float(self.center[j])).collect();
            let w = &fit.planes[i];
            let lifted = Mat::vstack(&[&Mat::zeros(1, w.cols()), w]);
            let coeffs = solve_triangular_mat(&self.dictionaries[i].r, &lifted, false, false)?;
            let basis = monomials_of(&z, &layout(axis.len(), 2).words);
            coordinates[i] = (0..w.cols()).map(|j| linear(&basis, coeffs.col_iter(j))).collect();
        }
        let m = coordinates[0].len();
        let fields: Vec<Expr> = coordinates[0].iter().chain(&coordinates[1]).cloned().collect();
        let names: Vec<Expr> = (0..fields.len()).map(|i| Expr::symbol(&format!("u{i}"))).collect();
        let a = monomials_of(&names[..m], &layout(m, fit.orders[0]).words);
        let b = monomials_of(&names[m..], &layout(fields.len() - m, fit.orders[1]).words);
        let mut pairing = fit.table.map(|v| (self.unit * self.spread) * v);
        pairing[(0, 0)] += self.unit * self.offset;
        let readout = Expr::sum(a.iter().enumerate().map(|(i, term)| term * linear(&b, pairing.row(i).iter().copied())));
        let expression = readout.transform(&|e| names.iter().position(|name| name == e).map(|i| fields[i].clone()));
        let error = err(&evaluate(&expression, self.x), self.y);
        Ok((expression, error))
    }
}

fn linear(terms: &[Expr], coefficients: impl Iterator<Item = f64>) -> Expr {
    Expr::sum(terms.iter().zip(coefficients).filter(|(_, c)| *c != 0.).map(|(t, c)| Expr::float(c) * t))
}

fn monomials_of(z: &[Expr], words: &[Vec<usize>]) -> Vec<Expr> {
    words.iter().map(|word| Expr::product(word.iter().map(|&j| z[j].clone()))).collect()
}

enum Yield {
    Nothing,
    Kept(f64, Box<Profile>),
    Found(Box<Expr>),
}

#[derive(Clone, Copy)]
struct Opening {
    ranks: [usize; 2],
    orders: [usize; 2],
    warm: bool,
}

#[derive(Clone, Copy)]
enum Followup {
    Refine(usize),
    Trade(usize),
    Grade(usize, [usize; 2]),
    Continue { ranks: [usize; 2], orders: [usize; 2], warm: bool, decay: i32 },
}

struct Attempt<'a> {
    split: &'a Split<'a>,
    weights: &'a Weights<'a>,
    pilot: &'a Profile,
    seed: &'a [Mat; 2],
    thorough: bool,
    deep: bool,
    strongest: bool,
}

impl Attempt<'_> {
    fn settle(&self, fit: Option<Profile>, keep: bool, abandoned: &Abandon) -> Result<Yield, LinAlgError> {
        let Some(fit) = fit else { return Ok(Yield::Nothing) };
        if fit.loss < 1e-18 {
            return Ok(match self.split.accept(self.weights, fit, abandoned)? {
                Some(found) => Yield::Found(Box::new(found)),
                None => Yield::Nothing,
            });
        }
        if keep {
            let value = score(self.split.groups(), &fit);
            return Ok(Yield::Kept(value, Box::new(fit)));
        }
        Ok(Yield::Nothing)
    }

    fn open(&self, job: Opening, abandoned: &Abandon) -> Result<Yield, LinAlgError> {
        let groups = self.split.groups();
        let start = if job.warm { self.weights.resize(groups, self.pilot, job.ranks)? } else { truncated(self.seed, job.ranks) };
        let steps = if self.thorough { 10 } else { 15 };
        let fit = self.weights.optimize(groups, start, job.orders, steps, None, abandoned);
        self.settle(fit, self.thorough, abandoned)
    }

    fn follow(&self, job: Followup, ranked: &[(f64, Box<Profile>)], abandoned: &Abandon) -> Result<Yield, LinAlgError> {
        let groups = self.split.groups();
        let w = self.weights;
        let fit = match job {
            Followup::Refine(at) => {
                let from = &ranked[at].1;
                w.refine(groups, from, 30, abandoned)
            }
            Followup::Trade(at) => {
                let start = w.resize(groups, &ranked[at].1, [2, 2])?;
                w.optimize(groups, start, [3, 3], 30, None, abandoned)
            }
            Followup::Grade(at, orders) => w.optimize(groups, ranked[at].1.planes.clone(), orders, 25, None, abandoned),
            Followup::Continue { ranks, orders, warm, decay } => {
                let start = if warm { w.resize(groups, self.pilot, ranks)? } else { truncated(self.seed, ranks) };
                w.continuation(groups, start, orders, decay, abandoned)
            }
        };
        self.settle(fit, false, abandoned)
    }

    fn run(&self, abandoned: &Abandon) -> Result<Option<Expr>, LinAlgError> {
        let groups = self.split.groups();
        let n = self.weights.rows();
        let mut openings = Vec::new();
        for (ranks, orders) in models(groups, n, self.deep) {
            openings.push(Opening { ranks, orders, warm: true });
            if self.deep && (ranks != [2, 2] || orders != [2, 2]) {
                openings.push(Opening { ranks, orders, warm: false });
            }
        }
        let mut ranked: Vec<(f64, Box<Profile>)> = Vec::new();
        let (yields, _) = race::<_, LinAlgError>(openings.len(), abandoned, &|i, abandoned| {
            let outcome = self.open(openings[i], abandoned)?;
            let found = matches!(outcome, Yield::Found(_));
            Ok((outcome, found))
        })?;
        for outcome in yields {
            match outcome {
                Yield::Found(found) => return Ok(Some(*found)),
                Yield::Kept(value, fit) => ranked.push((value, fit)),
                Yield::Nothing => {}
            }
        }
        ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut followups: Vec<Followup> = (0..ranked.len().min(if self.deep { 5 } else { 3 })).map(Followup::Refine).collect();
        if self.deep
            && let Some(at) = ranked.iter().position(|(_, fit)| fit.orders == [2, 2] && fit.ranks() == [3, 3])
        {
            followups.push(Followup::Trade(at));
            if self.strongest {
                followups.extend([[2, 3], [3, 2], [3, 3]].map(|orders| Followup::Grade(at, orders)));
            }
        }
        if self.strongest {
            for (ranks, orders) in models(groups, n, false) {
                if ranks.iter().chain(&orders).min() != Some(&2) {
                    continue;
                }
                for warm in [true, false] {
                    for decay in [4, 1] {
                        followups.push(Followup::Continue { ranks, orders, warm, decay });
                    }
                }
            }
        }
        let (yields, _) = race::<_, LinAlgError>(followups.len(), abandoned, &|i, abandoned| {
            let outcome = self.follow(followups[i], &ranked, abandoned)?;
            let found = matches!(outcome, Yield::Found(_));
            Ok((outcome, found))
        })?;
        for outcome in yields {
            if let Yield::Found(found) = outcome {
                return Ok(Some(*found));
            }
        }
        Ok(None)
    }
}

struct Ranked {
    score: f64,
    axes: [Vec<usize>; 2],
    dictionaries: [Dictionary; 2],
    pilot: Profile,
    seed: [Mat; 2],
}

pub(crate) fn recover_within(x: &Mat, y: &[f64], thorough: bool, abandoned: &Abandon) -> Result<Option<Expr>, LinAlgError> {
    let (n, d) = x.shape();
    if !(4..=8).contains(&d) || n < 48 {
        return Ok(None);
    }
    let unit = max_abs(y);
    let scale: Vec<f64> = (0..d).map(|j| x.col_iter(j).fold(0., |m: f64, v| m.max(v.abs()))).collect();
    if unit == 0. || scale.contains(&0.) {
        return Ok(None);
    }
    let mut z = Mat::from_fn(n, d, |i, j| x[(i, j)] / scale[j]);
    let center = col_means(&z);
    for row in 0..n {
        for (v, c) in z.row_mut(row).iter_mut().zip(&center) {
            *v -= c;
        }
    }
    let t: Vec<f64> = y.iter().map(|v| v / unit).collect();
    let (offset, spread) = (median(&t), std(&t));
    if spread == 0. || (0..d).any(|j| ptp(&z.col(j)) == 0.) {
        return Ok(None);
    }
    let t: Vec<f64> = t.iter().map(|v| (v - offset) / spread).collect();
    let level = mean(&t);
    let centered: Vec<f64> = t.iter().map(|v| v - level).collect();
    let original = Weights::tempered(&t);

    let pilots: Vec<Result<Option<Ranked>, LinAlgError>> = cuts(d)
        .into_par_iter()
        .map(|(left, right)| {
            if abandoned() || left.len().max(right.len()) > 4 {
                return Ok(None);
            }
            let (Some(first), Some(second)) = (dictionary(&z, &left), dictionary(&z, &right)) else { return Ok(None) };
            let explained = |q: &Mat| {
                let projection = q.matvec(&q.tmatvec(&centered).iter().map(|v| v / n as f64).collect::<Vec<_>>());
                let miss: Vec<f64> = centered.iter().zip(&projection).map(|(c, p)| c - p).collect();
                norm(&miss) <= 1e-8 * (n as f64).sqrt()
            };
            if explained(&first.q) || explained(&second.q) {
                return Ok(None);
            }
            let groups = [&first.q, &second.q];
            let seed = original.seed(groups)?;
            let ranks = if size([first.q.cols(), second.q.cols()], [2, 2], [2, 2]) + 12 <= n { [2, 2] } else { [1, 1] };
            let steps = if thorough { 5 } else { 3 };
            let Some(pilot) = original.optimize(groups, truncated(&seed, ranks), [2, 2], steps, None, abandoned) else {
                return Ok(None);
            };
            let score = score(groups, &pilot);
            Ok(Some(Ranked { score, axes: [left, right], dictionaries: [first, second], pilot, seed }))
        })
        .collect();
    let mut ranked: Vec<Ranked> = Vec::new();
    for pilot in pilots {
        ranked.extend(pilot?);
    }
    ranked.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(if thorough { 6 } else { 1 });

    let restarts: Vec<(usize, bool)> =
        (0..ranked.len()).flat_map(|index| (0..if thorough && index < 3 { 2 } else { 1 }).map(move |r| (index, r == 1))).collect();
    let (runs, _) = race::<_, LinAlgError>(restarts.len(), abandoned, &|i, abandoned| {
        let (index, leverage) = restarts[i];
        let entry = &ranked[index];
        let split = Split { x, y, center: &center, scale: &scale, unit, offset, spread, axes: &entry.axes, dictionaries: &entry.dictionaries };
        let groups = split.groups();
        let deep = thorough && index < 3;
        let found = if leverage {
            let lengths = |q: &Mat| -> Vec<f64> { q.row_iter().map(|r| 1. + dot(r, r)).collect() };
            let weight: Vec<f64> = lengths(groups[0]).iter().zip(&lengths(groups[1])).map(|(a, b)| 1. / (a * b)).collect();
            let level = mean(&weight);
            let weights = Weights::new(&t, weight.iter().map(|w| w / level).collect());
            let seed = weights.seed(groups)?;
            let planes = truncated(&seed, entry.pilot.ranks());
            match weights.optimize(groups, planes, [2, 2], 8, None, abandoned) {
                Some(pilot) => {
                    let attempt = Attempt { split: &split, weights: &weights, pilot: &pilot, seed: &seed, thorough, deep, strongest: deep && index == 0 };
                    attempt.run(abandoned)?
                }
                None => None,
            }
        } else {
            let attempt = Attempt { split: &split, weights: &original, pilot: &entry.pilot, seed: &entry.seed, thorough, deep, strongest: deep && index == 0 };
            attempt.run(abandoned)?
        };
        let done = found.is_some();
        Ok((found, done))
    })?;
    Ok(runs.into_iter().flatten().next())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: usize, cols: usize, seed: u64) -> Mat {
        let mut state = seed;
        Mat::from_fn(rows, cols, |_, _| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.
        })
    }

    fn close(a: &Mat, b: &Mat, upper_only: bool) {
        assert_eq!(a.shape(), b.shape());
        let scale = max_abs(b.as_slice());
        for i in 0..a.rows() {
            for j in if upper_only { i } else { 0 }..a.cols() {
                assert!((a[(i, j)] - b[(i, j)]).abs() <= 1e-12 * scale, "({i}, {j}): {} vs {}", a[(i, j)], b[(i, j)]);
            }
        }
    }

    #[test]
    fn layouts_index_products_of_monomials() {
        let l = layout(2, 2);
        assert_eq!(l.width(), 6);
        assert_eq!(l.moments(), 15);
        let u = Mat::from_rows(&[[0.3, -1.7]]);
        let all = monomial_rows(&u.t(), l, None);
        for i in 0..6 {
            for j in 0..6 {
                let product = all[(i, 0)] * all[(j, 0)];
                assert!((all[(l.sum[i * 6 + j], 0)] - product).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn structured_products_match_the_dense_ones() {
        let n = 60;
        let response: Vec<f64> = table(n, 1, 7).into_vec();
        let weights = Weights::tempered(&response);
        let groups = [table(n, 5, 1), table(n, 9, 2)];
        let views = [&groups[0], &groups[1]];
        let planes = [qr(&table(5, 2, 3)).0, qr(&table(9, 3, 4)).0];
        let orders = [2, 2];
        let fit = weights.profile(views, planes, orders, None).expect("a well-posed profile");
        let layouts = [layout(2, 2), layout(3, 2)];
        let (u, v) = (groups[0].matmul(&fit.planes[0]), groups[1].matmul(&fit.planes[1]));
        let design = products(&fit.bases[0], &fit.bases[1], Some(&weights.weight));
        close(&weights.gram(&u, &v, layouts), &design.gram(), true);
        let fitted = design.matvec(fit.table.as_slice());
        let gradient = design.tmatvec(&weights.target.iter().zip(&fitted).map(|(t, f)| t - f).collect::<Vec<_>>());
        assert!(max_abs(&gradient) < 1e-9, "{}", max_abs(&gradient));
        let tangent = weights.tangent(views, &fit, true);
        close(&weights.tangent_gram(&tangent), &tangent.jac.gram(), false);
    }
}
