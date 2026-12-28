use rustc_hash::FxHashMap;

use super::{Data, Expr, Mat, Term, axis, axpy, dot, exponent, horner, monomial, norm, powers, solve};
use std::collections::hash_map::Entry;

fn face(terms: &mut Vec<Term>, t: Term) {
    if terms.contains(&t) {
        return;
    }
    let mut bits = t;
    while bits != 0 {
        let a = axis(bits.trailing_zeros() as usize / 4);
        face(terms, t - a);
        bits &= !(15 * a);
    }
    terms.push(t);
}

struct Bank<'a> {
    x: &'a Mat,
    weights: &'a [f64],
    index: FxHashMap<Term, usize>,
    terms: Vec<Term>,
    columns: Vec<f64>,
    energy: Vec<f64>,
    cross: Vec<f64>,
}

impl Bank<'_> {
    fn insert(&mut self, t: Term) {
        if let Entry::Vacant(slot) = self.index.entry(t) {
            slot.insert(self.terms.len());
            self.terms.push(t);
            self.columns.extend(self.x.row_iter().zip(self.weights).map(|(row, a)| a * monomial(t, row)));
        }
    }

    fn clear(&mut self) {
        self.index.clear();
        self.terms.clear();
        self.columns.clear();
        self.energy.clear();
        self.cross.clear();
    }

    fn update(&mut self, q: &Mat, start: usize, residual: &[f64]) {
        let n = residual.len();
        let old = self.energy.len();
        let columns = Mat::from_vec(self.terms.len(), n, std::mem::take(&mut self.columns));
        for k in start..q.rows() {
            let p = columns.matvec(q.row(k));
            for (e, p) in self.energy.iter_mut().zip(p) {
                *e -= p * p;
            }
        }
        if old < self.terms.len() {
            let fresh = columns.slice_rows(old, self.terms.len());
            let p = fresh.matmul(&q.t());
            self.energy.extend(fresh.row_iter().zip(p.row_iter()).map(|(c, p)| dot(c, c) - dot(p, p)));
        }
        self.cross = columns.matvec(residual);
        self.columns = columns.into_vec();
    }

    fn remove(&mut self, t: Term) {
        if let Some(&i) = self.index.get(&t) {
            self.energy[i] = f64::NEG_INFINITY;
        }
    }

    fn best(&self) -> Option<(Term, f64)> {
        let gain = |i: usize| if self.energy[i] > 0. { self.cross[i].powi(2) / self.energy[i] } else { 0. };
        let open = (0..self.terms.len()).filter(|&i| self.energy[i] != f64::NEG_INFINITY);
        open.map(|i| (self.terms[i], gain(i))).max_by(|a, b| a.1.total_cmp(&b.1))
    }
}

fn discover(data: &Data<'_>) -> Option<(Vec<Term>, Vec<f64>, f64)> {
    let d = data.x.cols();
    let w = data.y.iter().map(|y| (1. + y.abs()).powf(-0.35)).collect::<Vec<_>>();
    let mut residual = data.y.iter().zip(&w).map(|(y, a)| a * y).collect::<Vec<_>>();
    let size = norm(&residual);
    let mut terms = vec![0];
    let mut q = Mat::zeros(0, residual.len());
    let mut r = Vec::new();
    let mut c = Vec::new();
    let mut bank = Bank { x: data.x, weights: &w, index: FxHashMap::default(), terms: Vec::new(), columns: Vec::new(), energy: Vec::new(), cross: Vec::new() };
    let limit = 240.min(3 * data.y.len() / 5);
    let mut error;
    loop {
        let start = q.rows();
        for &t in &terms[start..] {
            bank.remove(t);
            let mut f: Vec<_> = data.x.row_iter().zip(&w).map(|(row, a)| a * monomial(t, row)).collect();
            let mut col = vec![0.; q.rows()];
            let raw = norm(&f);
            if !col.is_empty() {
                for _ in 0..2 {
                    let p = q.matvec(&f);
                    axpy(-1., &q.tmatvec(&p), &mut f);
                    axpy(1., &p, &mut col);
                }
            }
            let scale = norm(&f);
            if !scale.is_normal() || scale < 1e-10 * raw {
                return None;
            }
            for v in &mut f {
                *v /= scale;
            }
            let step = dot(&f, &residual);
            axpy(-step, &f, &mut residual);
            col.push(scale);
            r.push(col);
            let rows = q.rows() + 1;
            let mut flat = q.into_vec();
            flat.extend_from_slice(&f);
            q = Mat::from_vec(rows, residual.len(), flat);
            c.push(step);
        }
        error = norm(&residual) / size;
        let n = terms.len();
        if error < 1e-14 || n >= limit {
            break;
        }
        if (n >= 24 && error > 0.4) || (n >= 48 && error > 0.18) || (n >= 96 && error > 0.08) {
            return None;
        }
        if n <= 8 {
            for t in powers(d, 4) {
                if !terms.contains(&t) && (0..d).all(|j| exponent(t, j) <= 2) {
                    bank.insert(t);
                }
            }
        } else {
            let first = if start <= 8 {
                bank.clear();
                0
            } else {
                start
            };
            for &t in &terms[first..] {
                for j in 0..d {
                    let s = t + axis(j);
                    if exponent(t, j) < 3 && !terms.contains(&s) {
                        bank.insert(s);
                    }
                }
            }
        }
        bank.update(&q, start, &residual);
        let (winner, gain) = bank.best()?;
        if n == 1 && gain < 0.28 * size.powi(2) {
            return None;
        }
        face(&mut terms, winner);
        if terms.len() > limit {
            terms.truncate(n);
            break;
        }
    }
    if error > 1e-5 {
        return None;
    }
    for (i, col) in r.iter().enumerate().rev() {
        c[i] /= col[i];
        axpy(-c[i], &col[..i], &mut c[..i]);
    }
    Some((terms, c, error))
}

struct Factor {
    j: usize,
    pivot: usize,
    c: Vec<f64>,
}

fn factor(j: usize, terms: &[Term], co: &FxHashMap<Term, f64>, error: f64) -> Option<Factor> {
    let degree = terms.iter().map(|&t| exponent(t, j)).max()?;
    if degree == 0 {
        return None;
    }
    let mut gram = [[0.; 4]; 4];
    for &t in terms {
        if exponent(t, j) != 0 || t == 0 || (t.is_power_of_two() && t.trailing_zeros().is_multiple_of(4)) {
            continue;
        }
        let col: [f64; 4] = std::array::from_fn(|k| co.get(&(t + k as Term * axis(j))).copied().unwrap_or(0.));
        for h in 0..=degree {
            for k in 0..=degree {
                gram[h][k] += col[h] * col[k];
            }
        }
    }
    let pivot = (0..=degree).max_by(|&a, &b| gram[a][a].total_cmp(&gram[b][b]))?;
    let g = gram[pivot][pivot];
    let tol = (20. * error).max(1e-7);
    let mut c = Vec::with_capacity(degree + 1);
    for k in 0..=degree {
        let v = gram[pivot][k] / g;
        if !v.is_finite() || gram[k][k] - v * gram[pivot][k] > tol * tol * g {
            return None;
        }
        c.push(v);
    }
    while c.len() > 1 && c.last()?.abs() <= error.max(1e-9) {
        c.pop();
    }
    (c.len() > 1).then_some(Factor { j, pivot, c })
}

fn refine(data: &Data<'_>, terms: &[Term], mut factors: Vec<Factor>) -> Option<Expr> {
    let d = data.x.cols();
    let m = terms.len();
    let n = m + d + 1;
    let width = n + factors.iter().map(|f| f.c.len() - 1).sum::<usize>();
    if width > 112.min(data.y.len() / 3) {
        return None;
    }
    let mut c = vec![0.; n];
    let mut values = vec![0.; factors.len()];
    let mut r = vec![0.; data.y.len()];
    for step in 0..5 {
        let mut a = Mat::zeros(data.y.len(), if step == 0 { n } else { width });
        for (i, &y) in data.y.iter().enumerate() {
            let x = data.x.row(i);
            let w = 1. / (0.001 + y.abs());
            for (f, v) in factors.iter().zip(&mut values) {
                *v = f.c.iter().rev().fold(0., |r, k| r * x[f.j] + k);
            }
            let product = values.iter().product::<f64>();
            let (basis, jac) = a.row_mut(i).split_at_mut(n);
            for (v, &t) in basis.iter_mut().zip(terms) {
                *v = monomial(t, x) * w;
            }
            let load = dot(&basis[..m], &c[..m]);
            for v in &mut basis[..m] {
                *v *= product;
            }
            for (v, z) in basis[m..].iter_mut().zip(x) {
                *v = w * z;
            }
            basis[n - 1] = w;
            r[i] = w * y - dot(&c, basis);
            if step > 0 {
                let mut out = jac.iter_mut();
                for (j, f) in factors.iter().enumerate() {
                    let mut z = load * values[..j].iter().chain(&values[j + 1..]).product::<f64>();
                    for k in 0..f.c.len() {
                        if k != f.pivot {
                            *out.next()? = z;
                        }
                        z *= x[f.j];
                    }
                }
            }
        }
        let delta = solve(&mut a, &r)?;
        axpy(1., &delta[..n], &mut c);
        if step > 0 {
            let mut dv = delta[n..].iter();
            for f in &mut factors {
                for (k, v) in f.c.iter_mut().enumerate() {
                    if k != f.pivot {
                        *v += dv.next()?;
                    }
                }
            }
        }
    }
    let x = (0..d).map(Expr::sym).collect::<Vec<_>>();
    for eps in [1e-13, 0.] {
        let mut product = Expr::one();
        for f in &factors {
            let p = f.c.iter().rev().fold(Expr::zero(), |a, v| {
                a * &x[f.j]
                    + if v.abs() <= eps {
                        Expr::zero()
                    } else if *v == 1. {
                        Expr::one()
                    } else {
                        Expr::float(*v)
                    }
            });
            product = product * p;
        }
        let load = terms.iter().copied().zip(c.iter().copied()).filter(|(_, b)| b.abs() > eps).collect::<Vec<_>>();
        let mut expr = &product * horner(&load, &x);
        for (j, &v) in c[m..].iter().enumerate() {
            if v.abs() > eps {
                expr = expr + if j == d { Expr::float(v) } else { Expr::float(v) * &x[j] };
            }
        }
        if let Some(law) = data.checked(expr) {
            return Some(law);
        }
    }
    None
}

pub(super) fn identify(data: &Data<'_>) -> Option<Expr> {
    let (mut terms, c, error) = discover(data)?;
    let co = terms.iter().copied().zip(c).collect::<FxHashMap<_, _>>();
    let factors = (0..data.x.cols()).filter_map(|j| factor(j, &terms, &co, error)).collect::<Vec<_>>();
    if factors.len() < 2 {
        return None;
    }
    terms.retain(|&t| factors.iter().all(|f| exponent(t, f.j) == 0));
    terms.sort_unstable();
    if error > 1e-14 {
        let n = terms.len();
        for j in 0..data.x.cols() {
            if !terms[..n].contains(&axis(j)) {
                continue;
            }
            for i in 0..n {
                let t = terms[i] + axis(j);
                if terms[..n].binary_search(&t).is_ok() || t.trailing_zeros() as usize / 4 != j {
                    continue;
                }
                if (j..data.x.cols()).all(|k| exponent(t, k) == 0 || terms[..n].binary_search(&(t - axis(k))).is_ok()) {
                    terms.push(t);
                }
            }
        }
        if terms.len() + factors.iter().map(|f| f.c.len() - 1).sum::<usize>() + data.x.cols() + 1 > 112.min(data.y.len() / 3) {
            terms.truncate(n);
        } else {
            terms.sort_unstable();
        }
    }
    refine(data, &terms, factors)
}
