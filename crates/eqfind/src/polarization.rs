use std::cell::OnceCell;

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq_gelsy, max_abs, mean, median, norm};
use eqfind_core::{Columns, Expr, Mat};

use crate::descent::screen::directions;

mod logarithm;
mod quotient;
mod radical;
mod sections;
pub(super) use sections::sections;
#[cfg(test)]
mod tests;

struct Feature {
    expr: Expr,
    v: Vec<f64>,
}

impl Feature {
    fn times(&self, b: &Self) -> Self {
        Self { expr: &self.expr * &b.expr, v: self.v.iter().zip(&b.v).map(|(x, y)| x * y).collect() }
    }
}

type Number = fn(f64) -> Expr;

fn linear(terms: &[Feature], weights: &[f64], num: Number) -> Expr {
    Expr::sum(terms.iter().zip(weights).filter(|(_, c)| **c != 0.).map(|(a, &c)| num(c) * &a.expr))
}

struct Panel<'a> {
    x: &'a Mat,
    columns: OnceCell<Columns>,
    y: &'a [f64],
    affine: Vec<Feature>,
    unary: Vec<Feature>,
    products: Vec<Feature>,
}

fn agrees(expr: &Expr, cols: &Columns, y: &[f64]) -> bool {
    let Some(values) = predict(expr, cols) else { return false };
    let floor = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
    fvu(&values, y).is_some_and(|e| e <= 1e-22) && values.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor)
}

impl Panel<'_> {
    fn columns(&self) -> &Columns {
        self.columns.get_or_init(|| Columns::new(&self.x.slice_rows(0, self.y.len())))
    }

    fn emit(&self, build: impl Fn(Number) -> Expr) -> Option<Expr> {
        [constant as Number, Expr::float].into_iter().map(build).find(|e| agrees(e, self.columns(), self.y))
    }
}

fn sparse(mut a: Mat, y: &[f64]) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if scales.iter().any(|s| !s.is_finite() || *s == 0.) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (u, s) in row.iter_mut().zip(&scales) {
            *u /= s;
        }
    }
    let dense = lstsq_gelsy(&a, y, Some(1e-12)).ok()?.x;
    let cutoff = 1e-8 * max_abs(&dense);
    let ids: Vec<_> = (0..dense.len()).filter(|&j| dense[j].abs() > cutoff).collect();
    if ids.is_empty() || ids.len() + 4 > y.len() {
        return None;
    }
    let active = a.select_cols(&ids);
    let fit = lstsq_gelsy(&active, y, Some(1e-12)).ok()?;
    let residual: Vec<_> = active.row_iter().zip(y).map(|(r, t)| t - dot(r, &fit.x)).collect();
    if norm(&residual) > 1e-8 * norm(y) {
        return None;
    }
    let correction = lstsq_gelsy(&active, &residual, Some(1e-12)).ok()?;
    let mut out = vec![0.; a.cols()];
    for ((j, c), delta) in ids.into_iter().zip(fit.x).zip(correction.x) {
        out[j] = (c + delta) / scales[j];
    }
    all_finite(&out).then_some(out)
}

fn contrasts(base: &Mat, count: usize) -> Mat {
    directions(base, base.cols()..base.rows().min(base.cols() + count))
}

fn reject(v: &mut [f64], basis: &[f64]) {
    for q in basis.chunks_exact(v.len()) {
        axpy(-dot(v, q), q, v);
    }
}

fn extend(basis: &mut Vec<f64>, v: &mut [f64]) {
    let before = dot(v, v);
    reject(v, basis);
    let size = dot(v, v).sqrt();
    if size * size > 1e-20 * before {
        basis.extend(v.iter().map(|t| t / size));
    }
}

fn aligned(target: &[f64], column: &[f64], basis: &[f64], tmp: &mut [f64]) -> bool {
    tmp.copy_from_slice(column);
    reject(tmp, basis);
    let scale = dot(tmp, tmp);
    if scale <= 1e-20 * dot(column, column) {
        return false;
    }
    let ratio = dot(tmp, target) / scale;
    let tolerance = 1e-7 * ratio.abs() * scale.sqrt() + 1e-12;
    tmp.iter().zip(target).all(|(a, b)| (a * ratio - b).abs() < tolerance)
}

struct Block {
    feature: Feature,
    basis: Vec<f64>,
    has_square: bool,
    loss: f64,
}

impl Panel<'_> {
    fn pairs(&self) -> Option<Expr> {
        let (p, h, n) = (self.products.len(), self.affine.len(), self.y.len());
        if n < p + 2 * h + 5 {
            return None;
        }
        let base = Mat::from_fn(n, p, |i, j| self.products[j].v[i]);
        let q = contrasts(&base, 2 * h + 7);
        let mut y = q.matvec(self.y);
        let size = norm(&y);
        if size < 1e-10 * norm(self.y) {
            return None;
        }
        y.iter_mut().for_each(|t| *t /= size);
        let k = y.len();
        let mut v = vec![0.; n];
        let mut column = vec![0.; k];
        let mut tmp = vec![0.; k];
        let mut blocks = Vec::new();
        for a in &self.unary {
            for b in &self.affine {
                let feature = a.times(b);
                let mut basis = Vec::with_capacity(k * (h + 1));
                let mut add = |c: &Feature| {
                    let old = basis.len();
                    multiply(&feature.v, &c.v, &mut v);
                    project(&q, &v, &mut column);
                    if dot(&column, &column) > 1e-22 * dot(&v, &v) {
                        extend(&mut basis, &mut column);
                    }
                    old < basis.len()
                };
                for c in &self.affine {
                    add(c);
                }
                let has_square = add(&feature);
                tmp.copy_from_slice(&y);
                reject(&mut tmp, &basis);
                blocks.push(Block { feature, basis, has_square, loss: dot(&tmp, &tmp) });
            }
        }
        blocks.sort_unstable_by(|a, b| a.loss.total_cmp(&b.loss));
        let mut basis = Vec::with_capacity(2 * k * (h + 1));
        let mut residual = vec![0.; k];
        let leaders = (640 / blocks.len().max(1)).max(h - 1);
        for (i, a) in blocks.iter().take(leaders).enumerate() {
            for b in &blocks[i + 1..] {
                basis.clear();
                basis.extend_from_slice(&a.basis);
                for row in b.basis.chunks_exact(k) {
                    tmp.copy_from_slice(row);
                    extend(&mut basis, &mut tmp);
                }
                residual.copy_from_slice(&y);
                reject(&mut residual, &basis);
                if dot(&residual, &residual) < 1e-20 {
                    continue;
                }
                multiply(&a.feature.v, &b.feature.v, &mut v);
                project(&q, &v, &mut column);
                if aligned(&residual, &column, &basis, &mut tmp)
                    && let Some(law) = self.factor(a, b)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn factor(&self, left: &Block, right: &Block) -> Option<Expr> {
        let (u, v) = (&left.feature, &right.feature);
        let (p, h) = (self.products.len(), self.affine.len());
        let design = Mat::from_fn(self.y.len(), p + 2 * h + 3, |i, j| {
            if j < p {
                self.products[j].v[i]
            } else if j < p + h {
                u.v[i] * self.affine[j - p].v[i]
            } else if j < p + 2 * h {
                v.v[i] * self.affine[j - p - h].v[i]
            } else {
                [u.v[i].powi(2), u.v[i] * v.v[i], v.v[i].powi(2)][j - p - 2 * h]
            }
        });
        let w = sparse(design, self.y)?;
        let (l, tail) = w[p..].split_at(h);
        let (m, abc) = tail.split_at(h);
        let a = if left.has_square { abc[0] } else { 0. };
        let b = abc[1];
        let c = if right.has_square { abc[2] } else { 0. };
        if b == 0. {
            return None;
        }
        let product = |num: Number| {
            if a == 0. && c == 0. {
                (&u.expr + linear(&self.affine, m, num) / num(b)) * (num(b) * &v.expr + linear(&self.affine, l, num))
            } else {
                let (pivot, other, weight, lin) = if a.abs() >= c.abs() { (u, v, a, l) } else { (v, u, c, m) };
                num(weight) * (&pivot.expr + (num(b) * &other.expr + linear(&self.affine, lin, num)) / num(2. * weight)).powi(2)
            }
        };
        let mut rest = predict(&product(Expr::float), self.columns())?;
        rest.iter_mut().zip(self.y).for_each(|(r, t)| *r = t - *r);
        let shift = mean(&rest);
        let size = max_abs(self.y);
        if rest.iter().all(|t| (t - shift).abs() <= 1e-9 * size) {
            let shift = if shift.abs() <= 1e-14 * size { 0. } else { shift };
            return self.emit(|num| product(num) + num(shift));
        }
        let trend = sparse(Mat::from_fn(self.y.len(), p, |i, j| self.products[j].v[i]), &rest)?;
        if trend.iter().filter(|&&c| c != 0.).count() > h {
            return None;
        }
        self.emit(|num| product(num) + linear(&self.products, &trend, num))
    }
}

fn multiply(a: &[f64], b: &[f64], out: &mut [f64]) {
    for ((t, x), y) in out.iter_mut().zip(a).zip(b) {
        *t = x * y;
    }
}

fn project(q: &Mat, v: &[f64], out: &mut [f64]) {
    for (t, row) in out.iter_mut().zip(q.row_iter()) {
        *t = dot(row, v);
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(1..=8).contains(&d) || x.rows() != y.len() || y.len() < 20 {
        return None;
    }
    let p = (d + 1) * (d + 2) / 2;
    let n = (y.len() - (y.len() / 10).max(4)).min(p + 2 * d + 9);
    let observed = y;
    let y = &y[..n];
    if !all_finite(y) || !(1e-40..1e40).contains(&max_abs(y)) || y.iter().all(|&t| t == y[0]) {
        return None;
    }
    let mut affine = vec![Feature { expr: Expr::one(), v: vec![1.; n] }];
    let mut unary = Vec::new();
    for j in 0..d {
        let v: Vec<_> = x.col_iter(j).take(n).collect();
        if !all_finite(&v) || max_abs(&v) > 1e12 {
            return None;
        }
        let expr = Expr::sym(j);
        if v.iter().all(|t| *t >= 0.) {
            unary.push(Feature { expr: expr.sqrt(), v: v.iter().map(|t| t.sqrt()).collect() });
        }
        if !v.contains(&0.) {
            let log = if v.iter().all(|t| *t > 0.) { expr.log() } else { expr.abs().log() };
            unary.push(Feature { expr: log, v: v.iter().map(|t| t.abs().ln()).collect() });
        }
        if max_abs(&v) < 40. {
            unary.push(Feature { expr: expr.exp(), v: v.iter().map(|t| t.exp()).collect() });
        }
        affine.push(Feature { expr, v });
    }
    let products = affine.iter().enumerate().flat_map(|(i, a)| affine[..=i].iter().map(move |b| a.times(b))).collect();
    let panel = Panel { x, columns: OnceCell::new(), y, affine, unary, products };
    let law = panel.quotient().or_else(|| panel.pairs()).or_else(|| panel.roots()).or_else(|| panel.nested())?;
    agrees(&law, &Columns::new(x), observed).then_some(law)
}
