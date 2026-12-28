//! Recover a scalar measurement channel entangled with other inputs.
//! For a candidate argument t, form the row B from all remaining
//! coordinates and their products with the response. Seek two columns
//! a,b such that [Ba:Bb] varies smoothly with t. The coordinate is only
//! identifiable up to a Möbius map; division is postponed to the end.
use super::{Chart, Point, Readings};
use eqfind_core::{
    Expr, Mat,
    linalg::{dot, eigh, median, norm, solve_pos, svd},
};
use std::{array::from_fn, f64::consts::PI};

const K: usize = 16;
const D: usize = 2 * K;
const ORDER: usize = 12;
const MAX_DEGREE: usize = 24;
type Filter = [f64; K];
type Frame = [Filter; 2];
type Gradient = [f64; D];
fn ip(a: &Filter, b: &Filter) -> f64 {
    let mut lanes = [0.; 4];
    for i in 0..K {
        lanes[i % 4] += a[i] * b[i]
    }
    lanes.iter().sum()
}
fn orthogonalize(v: &mut Frame) -> Option<()> {
    for i in 0..2 {
        if i == 1 {
            let h = ip(&v[0], &v[1]);
            for j in 0..K {
                v[1][j] -= h * v[0][j]
            }
        }
        let r = 1. / ip(&v[i], &v[i]).sqrt();
        if !r.is_normal() {
            return None;
        }
        for a in &mut v[i] {
            *a *= r
        }
    }
    Some(())
}
struct Field<'a> {
    key: usize,
    charts: &'a [Chart],
    response: Chart,
    t: Vec<f64>,
    basis: Vec<Filter>,
    ortho: Mat,
    bases: Vec<usize>,
    k: usize,
}
impl<'a> Field<'a> {
    fn new(x: &Mat, y: &[f64], j: usize, charts: &'a [Chart], response: Chart) -> Option<Self> {
        let n = y.len();
        let bases = (0..x.cols()).filter(|&i| i != j).collect::<Vec<_>>();
        let k = 2 * (1 + bases.len());
        let mut order = (0..n).collect::<Vec<_>>();
        order.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
        let t = order.iter().map(|&i| x[(i, j)]).collect::<Vec<_>>();

        let mut b = Mat::zeros(n, k);
        for (row, &r) in b.as_mut_slice().chunks_exact_mut(k).zip(&order) {
            let z = response.at(y[r]);
            let d = 1. / z.hypot(1.);
            row[0] = d * z;
            row[1] = d;
            for (a, &i) in bases.iter().enumerate() {
                let v = charts[i].at(x[(r, i)]);
                row[2 * a + 2] = v * row[0];
                row[2 * a + 3] = v * row[1]
            }
        }
        let mut basis = vec![[0.; K]; n];
        let mut mix = Mat::zeros(k, k);
        for h in 0..k {
            let mut v = b.col(h);
            mix[(h, h)] = 1.;
            let a = norm(&v);
            for m in 0..h {
                let mut c = 0.;
                for (i, q) in basis.iter().enumerate() {
                    c += v[i] * q[m]
                }
                for (i, q) in basis.iter().enumerate() {
                    v[i] -= c * q[m]
                }
                for i in 0..=m {
                    mix[(h, i)] -= c * mix[(m, i)]
                }
            }
            let s = norm(&v);
            if !(s > a * 1e-9 && s.is_normal()) {
                return None;
            }
            for (i, q) in basis.iter_mut().enumerate() {
                q[h] = v[i] / s
            }
            for i in 0..=h {
                mix[(h, i)] /= s
            }
        }
        Some(Self { key: j, charts, response, t, basis, ortho: mix, bases, k })
    }
    // On a short interval, Bi a / Bi b ≈ Bj a / Bj b. Hence
    // (Bi ∧ Bj)·(a ∧ b) ≈ 0. Find the weakest exterior direction
    // and recover the plane from its skew-symmetric matrix.
    fn plane(&self) -> Option<Frame> {
        let k = self.k;
        let size = k * (k - 1) / 2;
        let n = self.basis.len();
        // The exterior direction needs more witnesses than coefficients.
        if n <= size + 1 {
            return None;
        }
        let mut b = Mat::zeros(n - 1, size);
        let gaps = self.t.windows(2).map(|p| p[1] - p[0]).collect::<Vec<_>>();
        let floor = median(&gaps) * 0.008;
        if !floor.is_normal() {
            return None;
        }
        for ((row, &gap), pair) in b.as_mut_slice().chunks_exact_mut(size).zip(&gaps).zip(self.basis.windows(2)) {
            let (a, t) = (&pair[0], &pair[1]);
            let mut id = 0;
            for i in 0..k {
                for j in i + 1..k {
                    row[id] = a[i] * t[j] - a[j] * t[i];
                    id += 1;
                }
            }
            let div = 1. / ((floor + gap) * (norm(row) + 1e-12));
            for t in row {
                *t *= div;
            }
        }
        let (s, v) = eigh(&b.gram()).ok()?;
        let gap = (s[0].max(0.) / s[1]).sqrt();
        if !(gap < 0.25) {
            return None;
        }
        let mut h = Mat::zeros(k, k);
        let mut pos = 0;
        for i in 0..k {
            for j in i + 1..k {
                h[(i, j)] = v[(pos, 0)];
                h[(j, i)] = -v[(pos, 0)];
                pos += 1;
            }
        }
        let r = svd(&h).ok()?;
        let frame = from_fn(|b| from_fn(|i| if i < k { r.u[(i, b)] } else { 0. }));
        Some(frame)
    }
}
struct Probe {
    v: Gradient,
    res: f64,
}
fn robust(rows: &[Probe], errors: &mut [f64], n: usize) -> Option<(Gradient, f64)> {
    if rows.len() < 2 * n {
        return None;
    }
    let mut t = [0.; D];
    let mut radius = 1.;
    let errors = &mut errors[..rows.len()];
    let mut h = Mat::zeros(n, n);
    for _ in 0..4 {
        for (w, q) in errors.iter_mut().zip(rows.iter()) {
            *w = (q.res - dot(&q.v[..n], &t[..n])).abs()
        }
        radius = median(errors);
        h.as_mut_slice().fill(0.);
        let mut b = [0.; D];
        for (p, &x) in rows.iter().zip(errors.iter()) {
            let wt = 1. / (x * x + (radius + 1e-14).powi(2));
            for i in 0..n {
                let g = wt * p.v[i];
                b[i] += g * p.res;
                for j in i..n {
                    h[(i, j)] += g * p.v[j]
                }
            }
        }
        let s = (0..n).map(|i| h[(i, i)]).fold(0., f64::max);
        for i in 0..n {
            h[(i, i)] += 1e-11 * s;
            for j in 0..i {
                h[(i, j)] = h[(j, i)]
            }
        }
        let u = solve_pos(&h, &b[..n]).ok()?;
        t[..n].copy_from_slice(&u);
    }
    Some((t, radius))
}
impl Field<'_> {
    fn lift(&self, mut c: Frame) -> Option<(Frame, f64)> {
        let n = self.basis.len();
        let k = self.k;
        let mut az = vec![0.; n];
        let mut derivatives = vec![[0.; D]; n];
        let mut rows = Vec::with_capacity(n);
        let mut price = 1.;
        let mut errors = vec![0.; n];
        // Differentiate the polar angle along the tangent of the
        // current two-plane. Eliminate the unknown function locally
        // by divided differences in t, not differences of raw y.
        for h in [3, 3, 4, 5, 6, 8, 10, 12] {
            for (r, v) in self.basis.iter().enumerate() {
                let a = ip(v, &c[0]);
                let b = ip(v, &c[1]);
                az[r] = a.atan2(b);
                let g = 1. / (a * a + b * b);
                for j in 0..k {
                    let u = (v[j] - a * c[0][j] - b * c[1][j]) * g;
                    derivatives[r][j] = u * b;
                    derivatives[r][j + k] = -u * a
                }
            }
            rows.clear();
            for i in 0..=n - h {
                let mut w = [1.; ORDER];
                let size = self.t[i + h - 1] - self.t[i];
                if !size.is_normal() {
                    continue;
                }
                for j in 1..h {
                    for p in 0..j {
                        let u = size / (self.t[i + j] - self.t[i + p]);
                        w[j] *= u;
                        w[p] *= -u;
                    }
                }
                let mut res = 0.;
                let mut v = [0.; D];
                for j in 0..h {
                    let delta = az[i + j] - az[i + h / 2];
                    res += w[j] * (delta - PI * (delta / PI).round());
                    for a in 0..2 * k {
                        v[a] += w[j] * derivatives[i + j][a]
                    }
                }
                let l = norm(&v[..2 * k]);
                if !(l > 1e-9 && l.is_normal()) {
                    continue;
                }
                for t in &mut v[..2 * k] {
                    *t /= l
                }
                rows.push(Probe { v, res: res / l })
            }
            let (dz, r) = robust(&rows, &mut errors, 2 * k)?;
            if norm(&dz[..2 * k]) > 0.6 {
                return None;
            }
            for j in 0..k {
                c[0][j] -= dz[j];
                c[1][j] -= dz[j + k];
            }
            orthogonalize(&mut c)?;
            price = r;
        }
        Some((c, price))
    }
    fn project(&self, c: Frame) -> Frame {
        from_fn(|i| from_fn(|j| if j < self.k { (0..self.k).map(|a| c[i][a] * self.ortho[(a, j)]).sum() } else { 0. }))
    }
}

// Compute two homogeneous polynomials and evaluate their angle even
// where the quotient would be singular. Coefficients alternate by side.
fn evaluate(coef: &[f64], x: f64) -> Point {
    let (mut v, mut w) = (0., 0.);
    let (mut b, mut d) = (1., x);
    for c in coef.chunks_exact(2) {
        v += c[0] * b;
        w += c[1] * b;
        (b, d) = (d, 2. * x * d - b)
    }
    let r = v.hypot(w);
    [v / r, w / r]
}
fn fit(v: &[f64], z: &[Point], rows: &[usize], order: usize) -> Option<Vec<f64>> {
    let mut b = Mat::zeros(rows.len(), 2 * order);
    for (row, &j) in b.as_mut_slice().chunks_exact_mut(2 * order).zip(rows) {
        let (mut p, mut q) = (1., v[j]);
        for ab in row.chunks_exact_mut(2) {
            ab[0] = z[j][0] * p;
            ab[1] = z[j][1] * p;
            (p, q) = (q, 2. * v[j] * q - p);
        }
    }
    let s = svd(&b).ok()?;
    let last = 2 * order - 1;
    (s.s[last] <= 1e-8 * s.s[0]).then(|| s.vt.row(last).to_vec())
}
fn consistent(v: &[f64], z: &[Point], u: &[f64], order: usize) -> bool {
    let error = v
        .iter()
        .zip(z)
        .map(|(&x, q)| {
            let a = evaluate(u, x);
            (a[0] * q[0] + a[1] * q[1]).powi(2)
        })
        .sum::<f64>();
    if !(error < 1e-12) {
        return false;
    }
    // Refit on a second stencil including the boundary slabs. Reject a
    // continuation if the two lines turn apart outside the observed arc.
    let rows = (0..v.len()).filter(|i| i % 3 != 1).step_by(v.len().div_ceil(480)).collect::<Vec<_>>();
    let Some(w) = fit(v, z, &rows, order) else { return false };
    (0..=96).all(|i| {
        let x = (i as f64 / 48. - 1.) * 1.5;
        let a = evaluate(u, x);
        let b = evaluate(&w, x);
        (a[0] * b[1] - a[1] * b[0]).abs() < 1e-5
    })
}
// Change basis once. The result is a Horner program with no sample rows.
fn polynomial(z: &Expr, u: &[f64], side: usize) -> Expr {
    let order = u.len() / 2;
    let mut b = [0.; MAX_DEGREE];
    let mut prev = [0.; MAX_DEGREE];
    let mut next = [0.; MAX_DEGREE];
    prev[0] = 1.;
    next[1] = 1.;
    b[0] = u[side];
    for h in 1..order {
        for j in 0..=h {
            b[j] += u[2 * h + side] * next[j]
        }
        if h + 1 < order {
            for j in (1..=h + 1).rev() {
                prev[j] = 2. * next[j - 1] - prev[j]
            }
            prev[0] *= -1.;
            std::mem::swap(&mut prev, &mut next)
        }
    }
    b[..order - 1].iter().rev().fold(Expr::float(b[order - 1]), |e, &c| e * z.clone() + Expr::float(c))
}
impl Field<'_> {
    fn solution(&self, input: &Readings, c: Frame) -> Option<Expr> {
        let n = input.y.len();
        let gain = self.t[0].midpoint(self.t[n - 1]);
        let scale = self.t[n - 1] - gain;
        let chan = Chart { center: gain, unit: scale };
        let v = self.t.iter().map(|&t| chan.at(t)).collect::<Vec<_>>();
        let f = self.project(c);
        let z = self
            .basis
            .iter()
            .map(|w| {
                let a = ip(w, &c[0]);
                let b = ip(w, &c[1]);
                let t = 1. / a.hypot(b);
                [a * t, b * t]
            })
            .collect::<Vec<_>>();
        let arms = self.bases.iter().map(|&i| self.charts[i].expr(Expr::sym(i))).collect::<Vec<_>>();
        let index = chan.expr(Expr::sym(self.key));

        let mut best = f64::INFINITY;
        let mut result = None;
        let trim = n / 20;
        let rows = (trim..n - trim).step_by(n.div_ceil(320)).enumerate().filter_map(|(i, j)| (i % 4 != 3).then_some(j)).collect::<Vec<_>>();
        for order in [2, 3, 4, 5, 6, 7, 9, 11, 14, 17, 21, MAX_DEGREE] {
            if 6 * order > rows.len() {
                break;
            }
            let Some(u) = fit(&v, &z, &rows, order) else { continue };
            if !consistent(&v, &z, &u, order) {
                continue;
            }
            let max = f.iter().flatten().map(|v| v.abs()).fold(0., f64::max);
            let pv: [Expr; 2] = from_fn(|b| polynomial(&index, &u, b));
            let side = |h: usize| {
                Expr::sum((0..2).map(|p: usize| {
                    let mut b = Expr::float(f[p][h]);
                    for (a, v) in arms.iter().enumerate() {
                        let s = f[p][2 * a + h + 2];
                        if s.abs() > 1e-13 * max {
                            b = b + Expr::float(s) * v.clone()
                        }
                    }
                    b * pv[p].clone()
                }))
            };
            let e = Expr::float(self.response.center) - Expr::float(self.response.unit) * side(1usize) / side(0usize);
            if let Some(err) = input.loss(&e)
                && err < best
            {
                best = err;
                result = Some(e);
                if err < 1e-22 {
                    break;
                }
            }
        }
        result
    }
}

pub(super) fn propose(input: &Readings) -> Option<Expr> {
    let (x, y) = (input.x, input.y);
    let charts = (0..x.cols()).map(|i| Chart::new(&x.col(i))).collect::<Option<Vec<_>>>()?;
    for i in 0..x.cols() {
        let Some(f) = Field::new(x, y, i, &charts, input.scale) else { continue };
        let Some(c) = f.plane() else { continue };
        let Some((v, risk)) = f.lift(c) else { continue };
        if risk < 1e-9
            && let Some(e) = f.solution(input, v)
        {
            return Some(e);
        }
    }
    None
}
