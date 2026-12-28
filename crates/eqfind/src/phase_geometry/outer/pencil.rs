use super::super::spectrum::fused;
use super::{Expr, Mat, Panel, Word, all_finite, analytic::Op, finish, norm, solve};
use eqfind_core::linalg::{qr_pivot, svd};
use eqfind_linalg::inv;

#[derive(Copy, Clone)]
struct Child {
    word: Word,
    inner: Option<Op>,
    leaf: Option<Op>,
}

impl Child {
    fn evaluate(self, row: &[f64]) -> [f64; 2] {
        let t = self.word.value(row);
        self.read(self.inner.map_or(t, |op| op.value(t)))
    }

    fn read(self, t: f64) -> [f64; 2] {
        if let Some(op) = self.leaf {
            [op.value(t), 0.]
        } else {
            let (s, c) = t.sin_cos();
            [s, c]
        }
    }

    fn expr(self, j: usize) -> Expr {
        if j == 0 {
            return Expr::one();
        }
        let mut t = self.word.expr();
        if let Some(op) = self.inner {
            t = op.apply(t);
        }
        if let Some(op) = self.leaf {
            op.apply(t)
        } else if j == 1 {
            t.sin()
        } else {
            t.cos()
        }
    }
}

const BLOCK: usize = 4;

struct Pencil<'a> {
    x: &'a Mat,
    y: &'a [f64],
    size: f64,
    order: Vec<usize>,
    prediction: Mat,
    sketch: Mat,
    node: Vec<[f64; 2]>,
}

impl<'a> Pencil<'a> {
    fn new(x: &'a Mat, y: &'a [f64], size: f64) -> Option<Self> {
        let m = x.cols() + 1;
        let r = 2 * m;
        let n = x.rows().min(96);
        let mut h = Mat::from_fn(n, r, |i, j| {
            let v = if j % m == x.cols() { 1. } else { x[(i, j % m)] };
            v * if j < m { 1. } else { -y[i] / size }
        });
        let scales = h.col_norms();
        if scales.iter().any(|s| !s.is_normal()) {
            return None;
        }
        for row in h.as_mut_slice().chunks_exact_mut(r) {
            for (p, s) in row.iter_mut().zip(&scales) {
                *p /= s;
            }
            let length = norm(row);
            for p in row {
                *p /= length;
            }
        }
        if !h.is_finite() {
            return None;
        }
        let (_, diag, mut order) = qr_pivot(&h.t());
        if diag[(r - 1, r - 1)].abs() < 1e-10 {
            return None;
        }
        order.truncate(3 * r + 6);
        let basis = inv(&h.select_rows(&order[..r])).ok()?;
        let prediction = h.select_rows(&order[r..]).matmul(&basis);
        let sketch = Mat::zeros(2 * r + 6, (2 * r).next_multiple_of(BLOCK));
        let node = vec![[0.; 2]; order.len()];
        Some(Self { x, y, size, order, prediction, sketch, node })
    }

    fn arguments(&self, word: Word) -> Vec<f64> {
        self.order.iter().map(|&i| word.value(self.x.row(i))).collect()
    }

    fn singular(&mut self, child: Child, inner: &[f64]) -> bool {
        let r = self.prediction.cols();
        let width = if child.leaf.is_some() { r } else { 2 * r };
        let n = width + 6;
        let mut low = [f64::INFINITY; 2];
        let mut high = [f64::NEG_INFINITY; 2];
        for (z, &t) in self.node.iter_mut().zip(inner).take(r + n) {
            *z = child.read(t);
            if !all_finite(z) {
                return false;
            }
            for h in 0..2 {
                low[h] = low[h].min(z[h]);
                high[h] = high[h].max(z[h]);
            }
        }
        let tolerance = 1e-10 * (high[0] - low[0]).max(high[1] - low[1]);
        if !tolerance.is_normal() {
            return false;
        }
        for i in 0..n {
            let row = self.sketch.row_mut(i);
            let base = self.node[r + i];
            for j in 0..r {
                let a = self.prediction[(i, j)];
                row[j] = a * (base[0] - self.node[j][0]);
                if width > r {
                    row[j + r] = a * (base[1] - self.node[j][1]);
                }
            }
        }
        let mut rank = 0;
        for col in 0..width {
            let mut k = rank;
            for i in rank + 1..n {
                if self.sketch[(i, col)].abs() > self.sketch[(k, col)].abs() {
                    k = i;
                }
            }
            let pivot = self.sketch[(k, col)];
            if pivot.abs() < tolerance {
                if col != rank {
                    return false;
                }
                continue;
            }
            let stride = self.sketch.cols();
            let rows = &mut self.sketch.as_mut_slice()[rank * stride..n * stride];
            let (top, rest) = rows.split_at_mut(stride);
            if k != rank {
                let offset = (k - rank - 1) * stride;
                top[col..width].swap_with_slice(&mut rest[offset + col..offset + width]);
            }
            let (top, _) = top[(col + 1) / BLOCK * BLOCK..].as_chunks::<BLOCK>();
            for row in rest.chunks_exact_mut(stride) {
                let h = -row[col] / pivot;
                let (row, _) = row[(col + 1) / BLOCK * BLOCK..].as_chunks_mut::<BLOCK>();
                for (p, t) in row.iter_mut().zip(top) {
                    *p = std::array::from_fn(|l| fused(h, t[l], p[l]));
                }
            }
            rank += 1;
        }
        rank + 1 == width
    }

    fn recover(&self, child: Child) -> Option<Expr> {
        let m = self.x.cols() + 1;
        let r = m * 2;
        let width = if child.leaf.is_some() { 2 * r } else { 3 * r };
        let column = |i: usize, j: usize, t: [f64; 2]| {
            let a = if j % m == m - 1 { 1. } else { self.x[(i, j % m)] };
            let b = if j % r < m { 1. } else { -self.y[i] };
            let u = if j < r { 1. } else { t[j / r - 1] };
            a * b * u / self.size.hypot(self.y[i])
        };
        let values: Vec<_> = self.x.row_iter().map(|row| child.evaluate(row)).collect();
        let mut short = Mat::from_fn(self.y.len().min(96), width, |i, j| column(i, j, values[i]));
        if !short.is_finite() {
            return None;
        }
        let lengths = short.col_norms();
        if lengths.iter().any(|s| !s.is_normal()) {
            return None;
        }
        for row in short.as_mut_slice().chunks_exact_mut(width) {
            for (v, w) in row.iter_mut().zip(&lengths) {
                *v /= w;
            }
        }
        let s = svd(&short).ok()?;
        if s.s[width - 1] > 1e-10 || s.s[width - 2] < 1e-8 {
            return None;
        }
        let q = s.vt.row(width - 1);
        let mut support: Vec<_> = (0..width).filter(|&j| q[j].abs() > 1e-9).collect();
        if !support.iter().any(|j| j % r >= m) || !support.iter().any(|j| j % r < m) {
            return None;
        }
        let pivot = support.iter().enumerate().max_by(|a, b| q[*a.1].abs().total_cmp(&q[*b.1].abs()))?.0;
        let anchor = support.swap_remove(pivot);
        let rhs: Vec<_> = (0..self.x.rows()).map(|i| -column(i, anchor, values[i])).collect();
        let mut a = Mat::from_fn(rhs.len(), support.len(), |i, k| column(i, support[k], values[i]));
        let mut beta = solve(&mut a, &rhs)?;
        support.push(anchor);
        beta.push(1.);
        finish(self.x, self.y, self.size, |num| {
            let mut sides = [Expr::zero(), Expr::zero()];
            for (j, &v) in support.iter().zip(&beta) {
                let mut term = num(v) * child.expr(j / r);
                if j % m != m - 1 {
                    term = term * Expr::sym(j % m);
                }
                let h = j % r / m;
                sides[h] = &sides[h] + term;
            }
            &sides[0] / &sides[1]
        })
    }
}

fn diagonal(panel: &Panel<'_>, y: &[f64], size: f64) -> Option<Expr> {
    let d = panel.x.cols();
    if d > 4 || y.iter().any(|v| v.signum() != y[0].signum()) {
        return None;
    }
    let mut lifted = Mat::zeros(y.len(), d);
    for degree in 2..=6 {
        for (u, &x) in lifted.as_mut_slice().iter_mut().zip(panel.x.as_slice()) {
            *u = x.powi(degree);
        }
        let Some(mut basis) = Pencil::new(&lifted, y, size) else { continue };
        for &word in &panel.weights {
            if word.right.is_none() || word.left == word.right {
                continue;
            }
            let child = Child { word, inner: None, leaf: Some(Op::Power(1)) };
            if basis.singular(child, &basis.arguments(word))
                && let Some(mut law) = basis.recover(child)
            {
                for j in 0..d {
                    let x = Expr::sym(j);
                    law = law.subs(&x, &x.powi(i64::from(degree)));
                }
                return Some(law);
            }
        }
    }
    None
}

pub(super) fn search(panel: &Panel<'_>, y: &[f64], size: f64) -> Option<Expr> {
    let mut basis = Pencil::new(panel.x, y, size)?;
    for &word in &panel.weights {
        if word.left.is_none() {
            continue;
        }
        let arguments = basis.arguments(word);
        let axis = word.right.is_none() && word.under.is_none();
        let letters = [None, Some(Op::Tan), Some(Op::Log), Some(Op::Sin), Some(Op::Power(2)), Some(Op::Power(3))];
        for &inner in &letters[..if axis { letters.len() } else { 2 }] {
            let inside: Vec<_> = arguments.iter().map(|&t| inner.map_or(t, |op| op.value(t))).collect();
            let leaves = [None, Some(Op::Tan), Some(Op::Exp), Some(Op::Log), Some(Op::Atan), Some(Op::Asin)];
            let count = if axis {
                leaves.len()
            } else if inner.is_none() {
                2
            } else {
                1
            };
            for &leaf in &leaves[..count] {
                let child = Child { word, inner, leaf };
                if basis.singular(child, &inside)
                    && let Some(law) = basis.recover(child)
                {
                    return Some(law);
                }
            }
        }
    }
    diagonal(panel, y, size)
}
