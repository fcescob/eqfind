//! A measured signal can carry a periodic factor in either side of a
//! fraction. Project away the other side first. A peak in log magnitude
//! identifies a fast carrier; on short arcs the projected coefficient
//! planes instead reveal the rate through their intersection.
mod crossings;
mod spectrum;
use super::{Dictionary, Op::*};
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    linalg::{QrFactor, axpy, dot, lstsq_gelsy, median, norm},
};
use spectrum::peaks;
use std::{
    array::from_fn,
    f64::consts::{PI, TAU},
};
#[derive(Copy, Clone)]
struct Ray {
    a: usize,
    b: usize,
    w: f64,
    phase: f64,
    score: f64,
}
impl Ray {
    fn value(&self, x: &[f64]) -> f64 {
        x[self.a] * if self.b == x.len() { 1. } else { x[self.b] }
    }
    fn expr(&self, d: usize) -> Expr {
        Expr::sym(self.a) * if self.b == d { Expr::one() } else { Expr::sym(self.b) }
    }
}

const K: usize = 24;
struct Project<'a, const N: usize> {
    x: &'a Mat,
    y: &'a [f64],
    b: Dictionary<N>,
    base: usize,
    axes: Vec<usize>,
    qr: QrFactor,
    rank: usize,
    unit: Vec<f64>,
    weight: [f64; N],
    q: Mat,
    load: bool,
}
impl<'a, const N: usize> Project<'a, N> {
    fn new(x: &'a Mat, y: &'a [f64], load: bool, cubic: bool) -> Option<Self> {
        let mut b = Dictionary::<N>::new(x);
        let d = x.cols();
        let a = median(&y[..N].iter().map(|t| t.abs()).collect::<Vec<_>>());
        let weight: [f64; N] = from_fn(|i| a / (a + y[i].abs()));
        let target: [f64; N] = from_fn(|i| if load { weight[i] } else { weight[i] * y[i] });
        let weight = if load { from_fn(|i| weight[i] * y[i]) } else { weight };
        for i in 1..=d {
            for j in i..=d {
                b.product(i, j)?;
            }
        }
        let base = b.len();
        if load && cubic {
            for i in d + 1..base {
                for j in b.nodes[i].2..=d {
                    b.product(i, j)?;
                }
            }
        }
        let end = b.len();
        if end + K > N {
            return None;
        }
        let mut m = Mat::from_fn(end, N, |i, j| b.v[i][j] * target[j]);
        let mut unit = vec![];
        for row in m.as_mut_slice().chunks_exact_mut(N) {
            let w = norm(row);
            if !w.is_normal() {
                return None;
            }
            unit.push(w);
            for v in row {
                *v /= w
            }
        }
        let mut qr = QrFactor::pivoted_rows(&m);
        let rank = (0..end).take_while(|&j| qr.r_col(j)[j].abs() > 1e-10).count();
        qr.truncate(rank);
        let mut q = Mat::zeros(K, N);
        for (i, v) in q.as_mut_slice().chunks_exact_mut(N).enumerate() {
            v[rank + i] = 1.;
            qr.apply_q(v)
        }
        let mut axes = (0..base).collect::<Vec<_>>();
        for i in 0..=d {
            for j in 1..=d {
                if i != j {
                    axes.extend(b.append(Div, i, j))
                }
            }
        }
        Some(Self { x, y, b, base, axes, qr, rank, unit, weight, q, load })
    }
    // This is the same fit for both initializers. Release the relative
    // gain, phase and rate, then require the result to lie in the whole
    // polynomial span, not just its compressed test directions.
    fn align(&self, p: Ray, t: &[f64; N], axes: [usize; 2], mut gain: f64) -> Option<Expr> {
        let l = &self.b.v[axes[0]];
        let zeros = [0.; N];
        let r = if axes[0] == axes[1] { &zeros } else { &self.b.v[axes[1]] };
        let (mut w, mut phase) = (p.w, p.phase);
        let mut last = f64::INFINITY;
        for _ in 0..12 {
            let mut deriv = [[0.; N]; 4];
            for i in 0..N {
                let (s, c) = (w * t[i] + phase).sin_cos();
                let y = (l[i] + gain * r[i]) * self.weight[i];
                deriv[0][i] = c * y;
                deriv[1][i] = c * r[i] * self.weight[i];
                deriv[2][i] = -s * y;
                deriv[3][i] = -s * y * t[i]
            }
            let mut v = [0.; K];
            let mut a = Mat::zeros(K, 3);
            for (j, q) in self.q.row_iter().enumerate() {
                v[j] = dot(q, &deriv[0]);
                for k in 0..3 {
                    a[(j, k)] = dot(q, &deriv[k + 1])
                }
            }
            let loss = norm(&v) / norm(&deriv[0]);
            if !(loss < last * 1.1) {
                return None;
            }
            last = loss;
            if loss < 1e-14 {
                let mut y = deriv[0];
                self.qr.apply_qt(&mut y);
                if norm(&y[self.rank..]) < 1e-9 * norm(&deriv[0]) {
                    return self.restore(p, axes, gain, w, phase, y);
                }
            }
            let c = lstsq_gelsy(&a, &v, Some(1e-11)).ok()?.x;
            gain -= c[0];
            phase -= c[1];
            w -= c[2];
        }
        None
    }
    fn restore(&self, p: Ray, axes: [usize; 2], gain: f64, w: f64, phase: f64, mut y: [f64; N]) -> Option<Expr> {
        for j in (0..self.rank).rev() {
            let p = self.qr.r_col(j);
            y[j] /= p[j];
            axpy(-y[j], &p[..j], &mut y[..j]);
        }
        let mag = norm(&y[..self.rank]);
        let mut terms = vec![];
        for (i, &j) in self.qr.perm()[..self.rank].iter().enumerate() {
            if y[i].abs() > 1e-7 * mag {
                terms.push(Expr::float(y[i] / self.unit[j]) * self.b.expr(j))
            }
        }
        let law = Expr::sum(terms);
        let amp = if axes[0] == axes[1] { self.b.expr(axes[0]) } else { self.b.expr(axes[0]) + Expr::float(gain) * self.b.expr(axes[1]) };
        let rhs = amp * (Expr::float(w) * p.expr(self.x.cols()) + Expr::float(phase)).cos();
        let e = if self.load { law / rhs } else { rhs / law };
        let pred = predict(&e, &Columns::new(self.x))?;
        let err = fvu(&pred, self.y)?;
        if err < 1e-18 && pred.iter().zip(self.y).all(|(p, y)| (y - p).abs() < 2e-8 * (1. + y.abs())) { Some(e) } else { None }
    }
}
pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || x.rows() < 96 {
        return None;
    }
    let peaks = peaks(x, y);
    if x.rows() >= 216 && !peaks.is_empty() {
        for load in [true, false] {
            let Some(f) = Project::<216>::new(x, y, load, true) else { continue };
            for &p in &peaks {
                if let Some(e) = f.peak(p) {
                    return Some(e);
                }
            }
        }
    }
    [false, true].into_iter().find_map(|load| Project::<72>::new(x, y, load, false)?.low())
}
