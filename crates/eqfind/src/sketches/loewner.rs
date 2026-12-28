//! Adaptive scalar rational approximation (AAA) in a discovered input
//! coordinate. Only a numerical candidate: a small residual on the fitting
//! interval cannot by itself establish the symbolic form of a law.

pub(crate) mod phase;

use eqfind_core::{
    Columns, Expr, Mat, Node,
    check::{fvu, predict},
    linalg::{median, svd},
};
use std::sync::LazyLock;
const MAX: usize = 32;
const NET: usize = 129;
type Coeff = [f64; MAX];
// Fixed Leja sequence. The expression contains coefficients on these
// data-independent centres, not the sample locations used during fitting.
static CENTRES: LazyLock<Coeff> = LazyLock::new(|| {
    let x: [f64; NET] = std::array::from_fn(|i| 2. * i as f64 / (NET - 1) as f64 - 1.);
    let mut dist = [1.; NET];
    let mut centres = [0.; MAX];
    for c in &mut centres {
        let k = (0..NET).max_by(|&i, &j| f64::total_cmp(&dist[i], &dist[j])).unwrap();
        *c = x[k];
        for (v, &t) in dist.iter_mut().zip(&x) {
            *v *= (t - *c).abs();
        }
    }
    centres
});
fn add(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Add([a, b].into()))
}
fn mul(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Mul([a, b].into()))
}
#[derive(Copy, Clone)]
struct Pair {
    num: Coeff,
    den: Coeff,
    n: usize,
}
impl Pair {
    // Clear barycentric denominators one factor at a time in a Newton
    // basis. Multiplying basis[j] by x - t gives basis[j+1] plus
    // (centre[j] - t) basis[j]. Both polynomials are finite at the knots.
    fn new(support: &[Sample], w: &Coeff) -> Self {
        let mut p = Self { num: [0.; MAX], den: [0.; MAX], n: support.len() };
        let mut product = [0.; MAX];
        product[0] = 1.;
        let nodes = &*CENTRES;
        for (i, r) in support.iter().enumerate() {
            let v = w[i] * r.y;
            let h = w[i];
            if i + 1 < MAX {
                product[i + 1] = product[i];
            }
            for j in (1..=i).rev() {
                let d = nodes[j] - r.x;
                p.num[j] = d.mul_add(p.num[j], p.num[j - 1]) + v * product[j];
                p.den[j] = d.mul_add(p.den[j], p.den[j - 1]) + h * product[j];
                product[j] = d.mul_add(product[j], product[j - 1]);
            }
            let d = nodes[0] - r.x;
            p.num[0] = p.num[0] * d + v * product[0];
            p.den[0] = p.den[0] * d + h * product[0];
            product[0] *= d;
        }
        p
    }
    fn at(&self, z: f64) -> f64 {
        let mut p = self.num[self.n - 1];
        let mut q = self.den[self.n - 1];
        for j in (0..self.n - 1).rev() {
            let h = z - CENTRES[j];
            p = h * p + self.num[j];
            q = h * q + self.den[j];
        }
        p / q
    }
    fn emit(&self, v: Expr) -> Expr {
        let poly = |c: &Coeff| {
            let mut e = Expr::float(c[self.n - 1]);
            for j in (0..self.n - 1).rev() {
                let a = if CENTRES[j] == 0. { v.clone() } else { add(v.clone(), Expr::float(-CENTRES[j])) };
                e = add(mul(e, a), Expr::float(c[j]));
            }
            e
        };
        mul(poly(&self.num), Expr::raw(Node::Pow(poly(&self.den), Expr::int(-1))))
    }
}
#[derive(Clone, Copy)]
struct Sample {
    x: f64,
    y: f64,
}
struct Poly {
    c: f64,
    r: f64,
    a: f64,
    m: f64,
    pair: Pair,
}
impl Poly {
    fn expr(&self, t: Expr) -> Expr {
        let z = mul(add(t, Expr::float(-self.c)), Expr::float(self.r.recip()));
        add(Expr::float(self.a), mul(Expr::float(self.m), self.pair.emit(z)))
    }
}

fn rank_fit(x: &[f64], y: &[f64], level: f64) -> Option<Poly> {
    let n = y.len();
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]));
    if order.windows(2).any(|p| x[p[0]] == x[p[1]] && y[p[0]] != y[p[1]]) {
        return None;
    }
    order.dedup_by_key(|i| x[*i]);
    let n = order.len();
    if n < 96 {
        return None;
    }
    let c = x[order[0]].midpoint(x[order[n - 1]]);
    let r = x[order[n - 1]] - c;
    if !r.is_normal() {
        return None;
    }
    let a = median(y);
    let m = y.iter().map(|t| (t - a).abs()).fold(0., f64::max);
    if !m.is_normal() {
        return None;
    }
    let rows = order.iter().map(|&i| Sample { x: (x[i] - c) / r, y: (y[i] - a) / m }).collect::<Vec<_>>();
    if rows.windows(3).filter(|v| (v[1].y - v[0].y) * (v[1].y - v[2].y) > 0.).count() > 2 * MAX {
        return None;
    }
    // Fit neither the exterior slabs nor a regular interior veto set.
    let edge = n / 40;
    let mut train = rows[edge..n - edge].iter().step_by(n.div_ceil(480)).enumerate().filter_map(|(i, &r)| (i % 5 != 1).then_some(r)).collect::<Vec<_>>();
    let limit = (train.len() / 6).min(MAX);
    let mut peak = train.iter().enumerate().max_by(|(_, x), (_, y)| x.y.abs().total_cmp(&y.y.abs()))?.0;
    let mut support = Vec::with_capacity(limit);
    let mut weights = [0.; MAX];
    let mut amplitude = [0.; MAX];
    let mut best = f64::INFINITY;
    let mut out = None;
    while support.len() < limit {
        support.push(train.swap_remove(peak));
        let k = support.len();
        let mut l = Mat::zeros(train.len(), k);
        amplitude[..k].fill(0.);
        for (i, row) in train.iter().enumerate() {
            for (j, s) in support.iter().enumerate() {
                let dx = row.x - s.x;
                if dx == 0. {
                    return None;
                }
                let v = (row.y - s.y) / dx;
                l[(i, j)] = v;
                amplitude[j] += v * v;
            }
        }
        for v in &mut amplitude[..k] {
            *v = v.sqrt().recip();
            if !v.is_normal() {
                return None;
            }
        }
        for row in l.as_mut_slice().chunks_exact_mut(k) {
            for (s, v) in row.iter_mut().zip(&amplitude) {
                *s *= v;
            }
        }
        // A right singular vector of the column-scaled Loewner matrix
        // supplies homogeneous weights. Select the next support at the
        // worst residual on the training rows, not on the veto set.
        let decomp = svd(&l).ok()?;
        let u = decomp.vt.row(k - 1);
        for j in 0..k {
            weights[j] = u[j] * amplitude[j];
        }
        let mut mag = -1.;
        for (i, r) in train.iter().enumerate() {
            let (mut p, mut q) = (0., 0.);
            for (s, w) in support.iter().zip(&weights) {
                let h = w / (r.x - s.x);
                p += h * s.y;
                q += h;
            }
            let err = if q == 0. { f64::INFINITY } else { (p / q - r.y).abs() };
            if i == 0 || err > mag {
                peak = i;
                mag = err;
            }
        }
        if mag < 1e-5 {
            let poly = Pair::new(&support, &weights);
            let mut risk = 0.;
            let mut maxerr = 0f64;
            for s in &rows {
                let e = (poly.at(s.x) - s.y) * m;
                let v = e / ((s.y * m + a).abs() + level);
                if !(v.abs() < 1e-6) {
                    risk = f64::INFINITY;
                    break;
                }
                risk += v * v;
                maxerr = maxerr.max(v.abs());
            }
            let score = risk / n as f64 + maxerr * maxerr * 0.02;
            if score < best && score < 1e-14 {
                best = score;
                out = Some(Poly { c, r, a, m, pair: poly });
                if score < 1e-22 {
                    break;
                }
            }
        }
    }
    out
}

// A good scalar coordinate need not be an individual input. Rank a
// complete one-operation dictionary by interpolation error on short
// chords. The fit itself does not use this score as evidence.
fn smoothness(q: &[f64; 96], y: &[f64], m: f64, scale: f64) -> Option<f64> {
    let mut ix = std::array::from_fn::<_, 96, _>(|i| i);
    ix.sort_unstable_by(|&i, &j| q[i].total_cmp(&q[j]));
    let mut loss = 0.;
    let mut base = 0.;
    let mut turns = 0;
    for r in ix.windows(3) {
        let (i, j, k) = (r[0], r[1], r[2]);
        let width = q[k] - q[i];
        if width == 0. {
            continue;
        }
        let step = (q[j] - q[i]) / width;
        let a = y[i] - y[j];
        let b = y[k] - y[j];
        turns += usize::from(a * b > 0.);
        loss += ((1. - step) * a + step * b).abs().min(scale);
        base += (y[j] - m).abs().min(scale);
    }
    (turns < 42 && loss < 0.7 * base).then_some(loss / base)
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 96 || x.cols() > 9 {
        return None;
    }
    let m = median(&y[..96]);
    let scale = median(&std::array::from_fn::<_, 96, _>(|i| (y[i] - m).abs()));
    if !scale.is_normal() {
        return None;
    }
    let level = 0.01 * median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let cols = Columns::new(x);
    let mut words = super::Words::<96>::new(x);
    words.grow();
    let b = &words.book;
    let mut indices: Vec<_> = (1..b.len()).filter_map(|j| Some((smoothness(&b.v[j], y, m, scale)? * (if j <= x.cols() { 1. } else { 3. }), j))).collect();
    indices.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    for (_, j) in indices.into_iter().take(3) {
        let v = b.expr(j);
        let Some(t) = predict(&v, &cols) else { continue };
        if let Some(q) = rank_fit(&t, y, level) {
            let e = q.expr(v);
            if let Some(p) = predict(&e, &cols)
                && fvu(&p, y).is_some_and(|s| s < 1e-14)
                && p.iter().zip(y).all(|(p, y)| (p - y).abs() < 1e-6 * (level + y.abs()))
            {
                return Some(e);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poles_at_support_nodes_are_removed_and_the_fit_continues() {
        let x = Mat::from_fn(256, 2, |i, j| if j == 0 { ((37 * i) % 253) as f64 } else { (i % 241) as f64 / 80. - 1.5 });
        let law = |r: &[f64]| {
            let v = r[1];
            (1. + 0.32 * v * v) / (1.1 + 0.3 * v + 0.08 * v.powi(4))
        };
        let y = x.row_iter().map(law).collect::<Vec<_>>();
        let model = propose(&x, &y).unwrap();
        let t = Mat::from_fn(97, 2, |i, j| if j == 0 { i as f64 } else { i as f64 / 24. - 2. });
        for table in [&x, &t] {
            let truth = table.row_iter().map(law).collect::<Vec<_>>();
            let prediction = predict(&model, &Columns::new(table)).unwrap();
            assert!(fvu(&prediction, &truth).unwrap() < 1e-18);
        }
        let mut bad = y.clone();
        bad[241] += 1.;
        assert!(propose(&x, &bad).is_none());
    }
}
