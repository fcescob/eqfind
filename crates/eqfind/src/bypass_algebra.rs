use std::cell::OnceCell;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, dot, lstsq_gelsy, max_abs, median, norm, qr_complete};
use eqfind_core::{Columns, Expr, Mat, Num};

use crate::descent::screen::misses;

mod compact;
mod damped;

struct Term {
    e: Expr,
    v: Vec<f64>,
}

impl Term {
    fn product(&self, b: &Self) -> Self {
        Self { e: &self.e * &b.e, v: self.v.iter().zip(&b.v).map(|(x, y)| x * y).collect() }
    }
}

type Number = fn(f64) -> Expr;

fn number(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 10000)
        && (x - q.to_f64()).abs() < 1e-10 * x.abs()
    {
        Expr::num(Num::Rat(q))
    } else if let Some(q) = limit_denominator(x, 1_000_000)
        && (x - q.to_f64()).abs() < 5e-14 * x.abs()
    {
        Expr::float(q.to_f64())
    } else {
        constant(x)
    }
}

fn linear<'a>(terms: impl IntoIterator<Item = &'a Term>, weights: &[f64], num: Number) -> Expr {
    Expr::sum(terms.into_iter().zip(weights).filter(|(_, c)| **c != 0.).map(|(t, &c)| num(c) * &t.e))
}

fn sparse(mut a: Mat, y: &[f64]) -> Option<Vec<f64>> {
    let p = a.cols();
    let scales = a.col_norms();
    if scales.iter().any(|s| !s.is_finite() || *s == 0.) {
        return None;
    }
    for r in a.as_mut_slice().chunks_exact_mut(p) {
        for (u, s) in r.iter_mut().zip(&scales) {
            *u /= s;
        }
    }
    let mut ids: Vec<_> = (0..p).collect();
    let tol = 1e-8 * norm(y);
    loop {
        if misses(&a, y, (y.len() as f64).sqrt() * tol) {
            return None;
        }
        let fit = lstsq_gelsy(&a, y, Some(1e-12)).ok()?;
        if a.row_iter().zip(y).any(|(r, t)| (dot(r, &fit.x) - t).abs() > tol) {
            return None;
        }
        let cutoff = 1e-8 * max_abs(&fit.x);
        let keep: Vec<_> = (0..ids.len()).filter(|&j| fit.x[j].abs() > cutoff).collect();
        if keep.is_empty() || keep.len() > 24 {
            return None;
        }
        if keep.len() == ids.len() {
            if fit.rank < ids.len() {
                return None;
            }
            let residual: Vec<_> = a.row_iter().zip(y).map(|(r, t)| t - dot(r, &fit.x)).collect();
            let step = lstsq_gelsy(&a, &residual, Some(1e-12)).ok()?;
            let mut out = vec![0.; p];
            for ((j, c), d) in ids.into_iter().zip(fit.x).zip(step.x) {
                out[j] = (c + d) / scales[j];
            }
            return all_finite(&out).then_some(out);
        }
        for (i, &j) in keep.iter().enumerate() {
            ids[i] = ids[j];
        }
        ids.truncate(keep.len());
        a = a.select_cols(&keep);
    }
}

fn weights(y: &[f64]) -> Vec<f64> {
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).max(f64::MIN_POSITIVE);
    y.iter().map(|t| (scale / (scale + t.abs())).powi(2)).collect()
}

fn contrasts(h: &Mat) -> Mat {
    let basis = qr_complete(h).0;
    Mat::from_fn(h.rows() - h.cols(), h.rows(), |i, j| basis[(j, h.cols() + i)])
}

fn tune(q: &Mat, target: &[f64], axes: &[&Term], rates: &mut [f64], carriers: &[&[f64]], square: bool) -> Option<f64> {
    let (n, h) = (q.cols(), carriers.len() + usize::from(square));
    let mut a = Mat::zeros(q.rows(), h);
    let mut jac = Mat::zeros(q.rows(), h + rates.len());
    let mut e = vec![0.; n];
    let mut v = vec![0.; n];
    let mut prev = rates.to_vec();
    let size = norm(target);
    let mut best = size;
    for _ in 0..16 {
        for (i, t) in e.iter_mut().enumerate() {
            *t = axes.iter().zip(&*rates).map(|(x, b)| b * x.v[i]).sum::<f64>().exp();
        }
        let project = |j, v: &[f64], a: &mut Mat| {
            for (i, row) in q.row_iter().enumerate() {
                a[(i, j)] = dot(row, v);
            }
        };
        for j in 0..h {
            let f = carriers.get(j).copied().unwrap_or(&e);
            for i in 0..n {
                v[i] = f[i] * e[i];
            }
            project(j, &v, &mut a);
        }
        if !a.is_finite() {
            return None;
        }
        let fit = lstsq_gelsy(&a, target, Some(1e-12)).ok()?;
        let r: Vec<_> = a.row_iter().zip(target).map(|(row, t)| t - dot(row, &fit.x)).collect();
        let loss = norm(&r);
        if loss >= best {
            for (x, b) in rates.iter_mut().zip(&prev) {
                *x = (*x + b) / 2.;
            }
            continue;
        }
        for (src, dst) in a.row_iter().zip(jac.as_mut_slice().chunks_exact_mut(h + rates.len())) {
            dst[..h].copy_from_slice(src);
        }
        prev.copy_from_slice(rates);
        let stalled = loss > 0.999999 * best;
        best = loss;
        if stalled || loss < 1e-14 * norm(target) {
            break;
        }
        for (i, t) in e.iter_mut().enumerate() {
            let sum = carriers.iter().zip(&fit.x).map(|(f, c)| c * f[i]).sum::<f64>();
            *t *= if square { sum + 2. * *t * fit.x[h - 1] } else { sum };
        }
        for (j, x) in axes.iter().enumerate() {
            for i in 0..n {
                v[i] = e[i] * x.v[i];
            }
            project(j + h, &v, &mut jac);
        }
        let step = lstsq_gelsy(&jac, &r, Some(1e-12)).ok()?;
        for (b, d) in rates.iter_mut().zip(&step.x[h..]) {
            *b += d;
        }
    }
    rates.copy_from_slice(&prev);
    Some(best / size)
}

struct Panel<'a> {
    x: &'a Mat,
    observed: &'a [f64],
    y: &'a [f64],
    columns: OnceCell<Columns>,
    poly: Vec<Term>,
    ends: Vec<usize>,
}

impl Panel<'_> {
    fn degree(&self, k: usize) -> &[Term] {
        &self.poly[..self.ends[k]]
    }

    fn columns(&self) -> &Columns {
        self.columns.get_or_init(|| Columns::new(self.x))
    }

    fn emit(&self, build: impl Fn(Number) -> Expr) -> Option<Expr> {
        self.emit_with(&[number, Expr::float], build)
    }

    fn emit_with(&self, choices: &[Number], build: impl Fn(Number) -> Expr) -> Option<Expr> {
        let cols = self.columns();
        let y = self.observed;
        let floor = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        choices.iter().copied().map(build).find(|e| {
            predict(e, cols)
                .is_some_and(|v| fvu(&v, y).is_some_and(|e| e <= 1e-22) && v.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor))
        })
    }

    fn root(&self, trend: &[&Term], q: &[Term], degree: usize, extra: &[(usize, usize)]) -> Option<Expr> {
        let (n, h) = (self.y.len(), trend.len());
        let p = h + q.len() + extra.len();
        if p + 6 > n {
            return None;
        }
        let mut w = if extra.is_empty() { vec![1.; n] } else { weights(self.y) };
        if degree == 0 {
            for (i, r) in w.iter_mut().enumerate() {
                *r = 1. / q.iter().map(|a| a.v[i].abs()).fold(1., f64::max);
            }
        }
        if degree > 2 {
            for x in &self.degree(1)[1..] {
                let size = 2. * median(&x.v.iter().map(|v| v.abs()).collect::<Vec<_>>());
                if size > 0. {
                    for (r, v) in w.iter_mut().zip(&x.v) {
                        if v.abs() > size {
                            *r *= (size / v.abs()).powi(degree as i32);
                        }
                    }
                }
            }
        }
        let a = Mat::from_fn(n, p, |i, j| {
            let v = if j < h {
                2. * self.y[i] * trend[j].v[i]
            } else if j < h + q.len() {
                q[j - h].v[i]
            } else {
                let (l, r) = extra[j - h - q.len()];
                trend[l].v[i] * trend[r].v[i]
            };
            w[i] * v
        });
        let mut z: Vec<_> = w.iter().zip(self.y).map(|(w, y)| w * y * y).collect();
        let t = sparse(a, &z)?;
        let mut sign = 0_i64;
        for (i, v) in z.iter_mut().enumerate() {
            let r = self.y[i] - trend.iter().zip(&t).map(|(x, c)| c * x.v[i]).sum::<f64>();
            if sign == 0 && r != 0. {
                sign = if r > 0. { 1 } else { -1 };
            }
            if r * (sign as f64) < 0. {
                return None;
            }
            *v = w[i] * r * r;
        }
        let c = sparse(Mat::from_fn(n, q.len(), |i, j| w[i] * q[j].v[i]), &z)?;
        self.emit(|num| linear(trend.iter().copied(), &t, num) + sign * &linear(q, &c, num).sqrt())
    }

    fn quotient(&self, logs: &[Term], other: &[&Term], left: &[Term], right: &[&Term], e: Option<&Term>) -> Option<Expr> {
        let den: Vec<_> = logs.iter().chain(other.iter().copied()).collect();
        let (n, h) = (self.y.len(), den.len());
        let p = h - 1 + usize::from(e.is_some()) * h;
        let width = p + left.len() * right.len();
        if width + 6 > n {
            return None;
        }
        let anchor = &logs[0].v;
        let r = (0..n).max_by(|&i, &j| anchor[i].abs().total_cmp(&anchor[j].abs()))?;
        if anchor[r] == 0. {
            return None;
        }
        let mut shift = vec![0.; h];
        for j in 1..logs.len() {
            shift[j] = den[j].v[r] / anchor[r];
        }
        let mut a = Mat::from_fn(n, width, |i, j| {
            if j < h - 1 {
                self.y[i] * (shift[j + 1] * anchor[i] - den[j + 1].v[i])
            } else if j < p {
                e.unwrap().v[i] * den[j + 1 - h].v[i]
            } else {
                let k = j - p;
                left[k / right.len()].v[i] * right[k % right.len()].v[i]
            }
        });
        let mut z: Vec<_> = anchor.iter().zip(self.y).map(|(l, y)| l * y).collect();
        if e.is_some() {
            for ((row, t), weight) in a.as_mut_slice().chunks_exact_mut(width).zip(&mut z).zip(weights(self.y)) {
                for v in row {
                    *v *= weight;
                }
                *t *= weight;
            }
        }
        let mut c = sparse(a, &z)?;
        let mut d = vec![1. - dot(&shift[1..], &c[..h - 1])];
        d.extend_from_slice(&c[..h - 1]);
        let pivot = (0..logs.len()).max_by(|&i, &j| d[i].abs().total_cmp(&d[j].abs()))?;
        let scale = d[pivot];
        let gain = e.map(|e| (e, c[h - 1 + pivot] / scale));
        for t in d.iter_mut().chain(&mut c[p..]) {
            *t /= scale;
            if t.abs() < 1e-12 {
                *t = 0.;
            }
        }
        self.emit(|num| {
            let denominator = linear(den.iter().copied(), &d, num);
            let mut bypass = if let Some((e, gain)) = gain { num(gain) * &e.e } else { Expr::int(0) };
            let numerator = Expr::sum(left.iter().zip(c[p..].chunks_exact(right.len())).filter_map(|(l, row)| {
                let term = linear(right.iter().copied(), row, num);
                if l.e == denominator {
                    bypass = &bypass + term;
                    None
                } else {
                    Some(&l.e * term)
                }
            }));
            bypass + numerator / denominator
        })
    }

    fn logs(&self) -> Vec<Term> {
        self.degree(1)[1..].iter().filter(|x| x.v.iter().all(|t| *t > 0.)).map(|x| Term { e: x.e.log(), v: x.v.iter().map(|t| t.ln()).collect() }).collect()
    }

    fn divided_logs(&self) -> Option<Expr> {
        let logs = self.logs();
        if logs.len() < 2 {
            return None;
        }
        let roots: Vec<_> = self.degree(1)[1..]
            .iter()
            .filter(|x| x.v.iter().all(|t| *t >= 0.))
            .map(|x| Term { e: x.e.sqrt(), v: x.v.iter().map(|t| t.sqrt()).collect() })
            .collect();
        let trend = (1..=3.min(self.ends.len() - 1)).rev().map(|k| self.degree(k)).find(|p| (p.len() + roots.len() + 1) * logs.len() + 6 <= self.y.len())?;
        let right: Vec<_> = trend.iter().chain(&roots).collect();
        self.quotient(&logs, &[], &logs, &right, None)
    }

    fn divided_exp(&self, e: &Term, exponentials: &[Term]) -> Option<Expr> {
        let axes = &self.degree(1)[1..];
        let mut den = self.logs();
        for (j, x) in axes.iter().enumerate() {
            for z in &axes[..j] {
                for (a, b) in [(1_i64, 1_i64), (1, -1), (-1, 1)] {
                    let value = |i: usize| a as f64 * x.v[i] + b as f64 * z.v[i];
                    if (0..self.y.len()).all(|i| value(i) > 0.) {
                        den.push(Term { e: (a * &x.e + b * &z.e).log(), v: (0..self.y.len()).map(|i| value(i).ln()).collect() });
                    }
                }
            }
        }
        if den.is_empty() {
            return None;
        }
        let other: Vec<_> = self.degree(1).iter().chain(exponentials).collect();
        if 2 * (other.len() + den.len()) + 3 * self.ends[1] + 5 > self.y.len() {
            return None;
        }
        for x in axes {
            let sin = Term { e: x.e.sin(), v: x.v.iter().map(|x| x.sin()).collect() };
            let cos = Term { e: x.e.cos(), v: x.v.iter().map(|x| x.cos()).collect() };
            if let Some(law) = self.quotient(&den, &other, self.degree(1), &[&self.poly[0], &sin, &cos], Some(e)) {
                return Some(law);
            }
        }
        None
    }

    fn exp_root(&self, e: &Term, axes: &[&Term], rates: Option<&mut [f64]>) -> Option<Expr> {
        let poly = self.degree(2);
        let n = self.y.len();
        let design = Mat::from_fn(n, poly.len() + 1, |i, j| if j == poly.len() { e.v[i] } else { poly[j].v[i] });
        let fit = lstsq_gelsy(&design, self.y, Some(1e-12)).ok()?.x;
        let scale = median(&self.y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        if design.row_iter().zip(self.y).all(|(r, t)| (dot(r, &fit) - t).abs() <= 1e-9 * (scale + t.abs()))
            && let Some(c) = sparse(design, self.y)
            && let Some(law) = self.emit(|num| linear(poly, &c, num) + num(c[poly.len()]) * &e.e)
        {
            return Some(law);
        }
        let mut ids: Vec<_> = (1..poly.len()).collect();
        let size: Vec<_> = poly.iter().zip(&fit).map(|(t, c)| c.abs() * norm(&t.v)).collect();
        ids.sort_unstable_by(|&a, &b| size[b].total_cmp(&size[a]));
        ids.truncate(7);
        let mut trend = vec![&poly[0]];
        trend.extend(ids.iter().map(|&j| &poly[j]));
        let mut extra = Vec::new();
        for i in 1..trend.len() {
            for j in 1..=i {
                if ids[i - 1] >= self.ends[1] || ids[j - 1] >= self.ends[1] {
                    extra.push((i, j));
                }
            }
        }
        let next;
        let k = trend.len();
        if let Some(b) = rates {
            let width = poly.len() + k + extra.len();
            if width + 2 * k + 6 > n {
                return None;
            }
            let w = weights(self.y);
            let h = Mat::from_fn(n, width, |i, j| {
                let v = if j < poly.len() {
                    poly[j].v[i]
                } else if j < poly.len() + k {
                    self.y[i] * trend[j - poly.len()].v[i]
                } else {
                    let (l, r) = extra[j - poly.len() - k];
                    trend[l].v[i] * trend[r].v[i]
                };
                v * w[i]
            });
            let mut q = contrasts(&h);
            for row in q.as_mut_slice().chunks_exact_mut(n) {
                for (u, t) in row.iter_mut().zip(&w) {
                    *u *= t;
                }
            }
            let z = q.matvec(&self.y.iter().map(|v| v * v).collect::<Vec<_>>());
            let mut carriers = vec![self.y];
            carriers.extend(trend.iter().map(|t| t.v.as_slice()));
            if tune(&q, &z, axes, b, &carriers, true)? > 1e-8 {
                return None;
            }
            next = self.exp_term(axes, b);
            trend.push(&next);
        } else {
            trend.push(e);
        }
        extra.extend((0..=k).map(|j| (k, j)));
        self.root(&trend, poly, 2, &extra)
    }

    fn exp_term(&self, axes: &[&Term], rates: &[f64]) -> Term {
        let e = linear(axes.iter().copied(), rates, number).exp();
        let mut v = self.columns().eval(&e);
        v.truncate(self.y.len());
        Term { e, v }
    }

    fn exponential(&self) -> Option<Expr> {
        let (n, poly) = (self.y.len(), self.degree(2));
        if n < poly.len() + 12 {
            return None;
        }
        let h = Mat::from_fn(n, poly.len(), |i, j| poly[j].v[i]);
        let q = contrasts(&h);
        let target = q.matvec(self.y);
        let trace = &target[..32.min(q.rows())];
        let energy = dot(trace, trace);
        if energy <= 1e-20 * dot(self.y, self.y) {
            return None;
        }
        let mut exp = Vec::new();
        let mut axes = Vec::new();
        for x in &self.degree(1)[1..] {
            if max_abs(&x.v) < 60. {
                axes.push(x);
                for s in [1_i64, -1] {
                    exp.push(Term { e: (s * &x.e).exp(), v: x.v.iter().map(|v| (s as f64 * v).exp()).collect() });
                }
            }
        }
        let mut best = Vec::new();
        let mut cutoff = 0.5;
        let mut projection = vec![0.; trace.len()];
        let mut score = |v: &[f64], ids: &[usize]| {
            for (p, r) in projection.iter_mut().zip(q.row_iter()) {
                *p = dot(v, r);
            }
            let gain = dot(&projection, trace).powi(2) / (energy * dot(&projection, &projection));
            if gain > cutoff {
                cutoff = gain;
                best.clear();
                best.extend_from_slice(ids);
            }
        };
        let mut pair = vec![0.; n];
        let mut triple = vec![0.; n];
        for (i, u) in exp.iter().enumerate() {
            score(&u.v, &[i]);
            for (j, v) in exp[..i / 2 * 2].iter().enumerate() {
                for r in 0..n {
                    pair[r] = u.v[r] * v.v[r];
                }
                score(&pair, &[i, j]);
                for (k, t) in exp[..j / 2 * 2].iter().enumerate() {
                    for r in 0..n {
                        triple[r] = pair[r] * t.v[r];
                    }
                    score(&triple, &[i, j, k]);
                }
            }
        }
        if best.is_empty() {
            return None;
        }
        let active: Vec<_> = best.iter().map(|&i| axes[i / 2]).collect();
        let mut rates: Vec<_> = best.iter().map(|i| if i % 2 == 0 { 1. } else { -1. }).collect();
        let e = self.exp_term(&active, &rates);
        if cutoff > 0.95
            && let Some(law) = self.exp_root(&e, &active, None)
        {
            return Some(law);
        }
        if let Some(law) = self.divided_exp(&e, &exp) {
            return Some(law);
        }
        let gap = tune(&q, &target, &active, &mut rates, &[&poly[0].v], false)?;
        if gap > 0.1 {
            return None;
        }
        let e = self.exp_term(&active, &rates);
        self.exp_root(&e, &active, Some(&mut rates))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(1..=8).contains(&d) || x.rows() != y.len() || y.len() < 32 || !all_finite(y) || !(1e-40..1e40).contains(&max_abs(y)) {
        return None;
    }
    let n = 128.min(y.len());
    let mut poly = vec![Term { e: Expr::one(), v: vec![1.; n] }];
    for j in 0..d {
        let v: Vec<_> = x.col_iter(j).take(n).collect();
        if !all_finite(&v) || max_abs(&v) > 1e10 {
            return None;
        }
        poly.push(Term { e: Expr::sym(j), v });
    }
    let mut ends = vec![1, d + 1];
    for k in 2..=10 {
        let width = ends[k - 1] * (d + k) / k;
        if k > 2 && width + 6 > n {
            break;
        }
        ends.push(width);
    }
    let m = (1..=5).rev().find(|&m| ends.get(2 * m).is_some_and(|p| p + ends[m] + 6 <= n));
    let cubic = ends.get(3).is_some_and(|&p| p + d + 7 <= n);
    ends.truncate(1 + (2 * m.unwrap_or(1)).max(if cubic { 3 } else { 2 }));
    let mut last: Vec<_> = (0..=d).collect();
    for k in 2..ends.len() {
        for i in ends[k - 2]..ends[k - 1] {
            for j in 1..=last[i] {
                poly.push(poly[i].product(&poly[j]));
                last.push(j);
            }
        }
    }
    let panel = Panel { x, observed: y, y: &y[..n], columns: OnceCell::new(), poly, ends };
    m.and_then(|m| {
        panel.root(&panel.degree(m).iter().collect::<Vec<_>>(), panel.degree(2 * m), 2 * m, &[]).or_else(|| panel.rational(m)).or_else(|| panel.compressed(m))
    })
    .or_else(|| panel.shared_branch())
    .or_else(|| panel.root_quotient())
    .or_else(|| panel.damped())
    .or_else(|| panel.divided_logs())
    .or_else(|| panel.exponential())
}

#[cfg(test)]
mod tests;
