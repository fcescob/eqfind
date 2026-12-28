use super::*;
use eqfind_core::{Node, linalg::all_finite};
use rustc_hash::FxHashMap;

const K: usize = 7;
type Ray = [f64; K];
fn trace(q: &Mat, v: &[f64]) -> Ray {
    std::array::from_fn(|i| dot(q.row(i), v))
}

fn product(cols: &Columns, e: &Expr, seen: &mut FxHashMap<Expr, Vec<f64>>) -> Option<Vec<f64>> {
    let Node::Mul(factors) = e.node() else { return predict(e, cols) };
    let mut out = vec![1.; cols.rows()];
    for f in factors.iter() {
        if !seen.contains_key(f) {
            seen.insert(f.clone(), cols.eval(f));
        }
        out.iter_mut().zip(&seen[f]).for_each(|(v, f)| *v *= f);
    }
    all_finite(&out).then_some(out)
}

pub(super) fn hidden_pair(s: &Solver, y: &[f64], h: &[Expr], terms: Vec<Expr>) -> Option<Expr> {
    if collides(s, y, h, &terms) { search_pairs(s, y, h, terms) } else { None }
}

fn collides(s: &Solver, y: &[f64], h: &[Expr], terms: &[Expr]) -> bool {
    if y.len() < h.len() + K + 3 {
        return false;
    }
    let mut mat = Mat::from_cols(&h.iter().map(|t| s.cols.eval(t)).chain([y.to_vec()]).collect::<Vec<_>>());
    let weight = weights(y);
    for (i, w) in weight.iter().enumerate() {
        mat.row_mut(i).iter_mut().for_each(|t| *t *= w);
    }
    let scales = mat.col_norms();
    if !scales.iter().all(|v| (1e-20..1e40).contains(v)) {
        return false;
    }
    for r in 0..mat.rows() {
        mat.row_mut(r).iter_mut().zip(&scales).for_each(|(v, w)| *v /= w);
    }
    let q = directions(&mat, h.len() + 1..h.len() + 1 + K);
    let mut seen = FxHashMap::default();
    let mut data = Vec::with_capacity(terms.len() * y.len());
    for u in terms {
        if let Some(values) = product(&s.cols, u, &mut seen) {
            data.extend(values.iter().zip(&weight).map(|(v, w)| v * w));
        }
    }
    let data = Mat::from_vec(data.len() / y.len(), y.len(), data);
    let traces = data.matmul(&q.t());
    let mut index = Vec::with_capacity(data.rows());
    for (row, sig) in data.row_iter().zip(traces.row_iter()) {
        let size = norm(sig);
        if !(size > 2e-10 * norm(row)) {
            return true;
        }
        let sig: Ray = std::array::from_fn(|k| sig[k] / size);
        index.push((sig[0].abs(), sig));
    }
    index.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    index.iter().enumerate().any(|(i, (key, sig))| index[i + 1..].iter().take_while(|t| t.0 - key <= 2e-7).any(|(_, t)| dot(sig, t).abs() > 1. - 1e-11))
}

fn search_pairs(s: &Solver, y: &[f64], h: &[Expr], terms: Vec<Expr>) -> Option<Expr> {
    if y.len() < h.len() + K + 3 {
        return None;
    }
    let mut mat = Mat::from_cols(&h.iter().map(|t| s.cols.eval(t)).chain([y.to_vec()]).collect::<Vec<_>>());
    let weight = weights(y);
    for (i, w) in weight.iter().enumerate() {
        for t in mat.row_mut(i) {
            *t *= w;
        }
    }
    let scales = mat.col_norms();
    if !scales.iter().all(|v| (1e-20..1e40).contains(v)) {
        return None;
    }
    for r in 0..mat.rows() {
        for (v, w) in mat.row_mut(r).iter_mut().zip(&scales) {
            *v /= w;
        }
    }
    let basis = qr_complete(&mat).0;
    let q = Mat::from_fn(K, y.len(), |i, j| basis[(j, h.len() + 1 + i)]);
    let mut index = Vec::new();
    let mut attempts = 32;
    let check = |u: &Expr, v: Option<&Expr>| {
        let mut a = h.to_vec();
        a.push(u.clone());
        a.extend(v.cloned());
        let law = linear(&s.cols, y, &a)?;
        accepts(&s.cols, y, &law).then_some(law)
    };
    for u in &terms {
        let Some(mut values) = predict(u, &s.cols) else {
            continue;
        };
        for (v, w) in values.iter_mut().zip(&weight) {
            *v *= w;
        }
        let mut sig = trace(&q, &values);
        let size = norm(&sig);
        if !(size > 1e-10 * norm(&values)) {
            if attempts > 0 {
                attempts -= 1;
                if let Some(law) = check(u, None) {
                    return Some(law);
                }
            }
            continue;
        }
        for v in &mut sig {
            *v /= size;
        }
        index.push((sig[0].abs(), sig, u));
    }
    let mut attempts = 48;
    index.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    for (i, (key, sig, u)) in index.iter().enumerate() {
        for (next, t, v) in &index[i + 1..] {
            if next - key > 1e-7 {
                break;
            }
            if dot(sig, t).abs() > 1. - 1e-12 {
                if let Some(law) = check(u, Some(v)) {
                    return Some(law);
                }
                attempts -= 1;
                if attempts == 0 {
                    return None;
                }
            }
        }
    }
    None
}

fn pairs(s: &Solver, y: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if d > 5 {
        return None;
    }
    let mut h = vec![Expr::one()];
    let mut terms = Vec::new();
    for (i, u) in s.axes.iter().enumerate() {
        h.push(u.clone());
        terms.extend([u.sin(), u.cos(), u.powi(-1), (2i64 * &u.powi(-1)).sin(), (2i64 * &u.powi(-1)).cos()]);
        if s.cols.col(i).iter().all(|v| *v > 0.) {
            h.push(u.sqrt());
            terms.push(u.log());
        }
        for (j, v) in s.axes.iter().enumerate() {
            if j <= i {
                h.push(u * v);
                if d <= 3 {
                    h.extend(s.axes[..=j].iter().map(|t| u * v * t));
                }
                let a = u * v;
                for wave in [a.sin(), a.cos()] {
                    terms.push(wave.clone());
                    terms.extend(s.axes.iter().map(|t| t * &wave));
                }
            }
            if i == j {
                continue;
            }
            if d <= 4 {
                terms.push(u.powi(3) * v);
                terms.push(u / v);
                if max_abs(s.cols.col(i)) < 80. {
                    for sign in [1i64, -1] {
                        let r = u * (sign * &(v.powi(2) * u.exp()) - u);
                        if s.cols.eval(&r).iter().all(|t| *t >= 0.) {
                            terms.push(r.sqrt());
                        }
                    }
                }
                for sign in [1i64, -1] {
                    let sum = u + sign * v;
                    for arg in [sum.clone(), u * &sum] {
                        if s.cols.eval(&arg).iter().all(|t| *t >= 0.) {
                            let root = arg.sqrt();
                            terms.push(root.clone());
                            terms.extend(s.axes.iter().map(|t| t * &root));
                        }
                    }
                    for w in &s.axes {
                        if w != u && w != v {
                            let q = w * (u + sign * &(u / v));
                            terms.extend([q.powi(2), q.powi(4)]);
                        }
                    }
                }
            }
        }
    }
    if d <= 4 { search_pairs(s, y, &h, terms) } else { hidden_pair(s, y, &h, terms) }
}

#[derive(Clone, Copy)]
enum Op {
    Minus,
    Plus,
    Times,
}

impl Op {
    fn value(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Minus => a - b,
            Self::Plus => a + b,
            Self::Times => a * b,
        }
    }
}

struct Phase {
    i: usize,
    j: usize,
    op: Op,
    cosine: bool,
    sign: i64,
    k: i64,
}

impl Phase {
    fn expr(&self, axes: &[Expr]) -> Expr {
        let (u, v) = (&axes[self.i], &axes[self.j]);
        let arg = match self.op {
            Op::Minus => u - v,
            Op::Plus => u + v,
            Op::Times => u * v,
        };
        let wave = if self.cosine { arg.cos() } else { arg.sin() };
        (self.k * &(self.sign * &wave).exp()).exp()
    }
}

fn composition(s: &Solver, y: &[f64]) -> Option<Expr> {
    let d = s.axes.len();
    if d > 4 || y.len() < 54 || max_abs(s.x.as_slice()) > 35. {
        return None;
    }
    let mut h = vec![Expr::one()];
    for x in &s.axes {
        h.extend([x.clone(), x.powi(2)]);
    }
    let mut phases = Vec::new();
    let mut values = Vec::new();
    let n = y.len();
    for i in 0..d {
        for j in 0..i {
            let (a, b) = (s.cols.col(i), s.cols.col(j));
            for op in [Op::Minus, Op::Plus, Op::Times] {
                for cosine in [true, false] {
                    let wave = a.iter().zip(b).map(|(&a, &b)| if cosine { op.value(a, b).cos() } else { op.value(a, b).sin() }).collect::<Vec<_>>();
                    for sign in [-1i64, 1] {
                        let outer: Vec<_> = wave.iter().map(|w| (sign as f64 * w).exp().exp()).collect();
                        for k in [-2i64, -1, 1, 2] {
                            phases.push(Phase { i, j, op, cosine, sign, k });
                            values.extend(outer.iter().map(|e| e.powi(k as i32)));
                        }
                    }
                }
            }
        }
    }
    let values = Mat::from_vec(phases.len(), n, values);
    for x in &s.axes {
        let g = x.exp();
        let a: Vec<_> = h.iter().cloned().chain(h.iter().map(|t| t * &g)).collect();
        let raw = s.cols.eval(&g);
        let w: Vec<_> = raw.iter().map(|v| 1. / (1. + v)).collect();
        let b = Mat::from_cols(&a.iter().map(|t| s.cols.eval(t).into_iter().zip(&w).map(|(x, w)| x * w).collect::<Vec<_>>()).collect::<Vec<_>>());
        let mut q = directions(&b, a.len()..a.len() + K);
        for row in q.as_mut_slice().chunks_exact_mut(w.len()) {
            row.iter_mut().zip(&w).for_each(|(q, w)| *q *= w);
        }
        let scaled = Mat::from_fn(K, y.len(), |i, j| q[(i, j)] * raw[j]);
        let traces = values.matmul(&scaled.t());
        for (i, u) in s.axes.iter().enumerate() {
            let z: Vec<_> = y.iter().zip(s.cols.col(i)).map(|(y, x)| y / x).collect();
            let target = trace(&q, &z);
            let size = norm(&target);
            if !(size > 1e-9) {
                continue;
            }
            for (p, sig) in phases.iter().zip(traces.row_iter()) {
                if dot(&target, sig).abs() < (1. - 1e-10) * size * norm(sig) {
                    continue;
                }
                let mut terms = a.clone();
                terms.push(&g * p.expr(&s.axes));
                if let Some(inner) = linear(&s.cols, &z, &terms) {
                    let law = u * inner;
                    if accepts(&s.cols, y, &law) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(s: &Solver, y: &[f64]) -> Option<Expr> {
    pairs(s, y).or_else(|| composition(s, y))
}
