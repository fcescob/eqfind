mod domain;
mod envelopes;
mod growth;
mod layers;
mod magnitude;
mod poles;
mod radicals;
mod resonance;
mod sidebands;
mod span;
#[cfg(test)]
mod tests;

use super::rational;
use super::screen::{directions, misses};
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{dot, lstsq_gelsy, max_abs, norm, ptp, qr_complete};
use eqfind_core::{Columns, Expr, Mat};

fn accepts(cols: &Columns, y: &[f64], e: &Expr) -> bool {
    predict(e, cols).is_some_and(|p| p.iter().zip(y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + 1e-12) && fvu(&p, y).is_some_and(|v| v <= 1e-22))
}

fn weights(z: &[f64]) -> Vec<f64> {
    let m = eqfind_core::linalg::median(&z.iter().map(|t| t.abs()).collect::<Vec<_>>()).max(1e-20);
    z.iter().map(|v| 1. / (1. + v.abs() / m)).collect()
}

fn linear(cols: &Columns, z: &[f64], basis: &[Expr]) -> Option<Expr> {
    let mut a = Mat::from_cols(&basis.iter().map(|b| cols.eval(b)).collect::<Vec<_>>());
    if !a.is_finite() || !z.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut rhs = weights(z);
    for (i, w) in rhs.iter_mut().enumerate() {
        for v in a.row_mut(i) {
            *v *= *w;
        }
        *w *= z[i];
    }
    let z = &rhs;
    let sizes = a.col_norms();
    if sizes.contains(&0.) {
        return None;
    }
    for i in 0..a.rows() {
        for (u, n) in a.row_mut(i).iter_mut().zip(&sizes) {
            *u /= n;
        }
    }
    let allowed = 2.1e-6 * z.iter().map(|t| (1. + t.abs()).powi(2)).sum::<f64>().sqrt();
    if misses(&a, z, allowed) {
        return None;
    }
    let fit = lstsq_gelsy(&a, z, Some(1e-11)).ok()?;
    let threshold = norm(z) * 1e-8;
    let keep: Vec<_> = fit.x.iter().enumerate().filter_map(|(i, c)| (c.abs() > threshold).then_some(i)).collect();
    if !(1..=12).contains(&keep.len()) {
        return None;
    }
    let small = a.select_cols(&keep);
    let fit = lstsq_gelsy(&small, z, Some(1e-12)).ok()?;
    if fit.rank < keep.len() || !small.row_iter().zip(z).all(|(r, t)| (dot(r, &fit.x) - t).abs() < 2e-6 * (1. + t.abs())) {
        return None;
    }
    Some(Expr::sum(keep.iter().zip(fit.x).map(|(&i, c)| rational(c / sizes[i]) * &basis[i])))
}

struct Screen {
    weights: Vec<f64>,
    directions: Mat,
    target: Vec<f64>,
    bound: f64,
}

impl Screen {
    fn new(cols: &Columns, z: &[f64], basis: &[Expr]) -> Option<Self> {
        let weights = weights(z);
        let mut a = Mat::from_cols(&basis.iter().map(|b| cols.eval(b)).collect::<Vec<_>>());
        let (n, p) = a.shape();
        for (i, w) in weights.iter().enumerate() {
            a.row_mut(i).iter_mut().for_each(|v| *v *= w);
        }
        let sizes = a.col_norms();
        if !a.is_finite() || sizes.contains(&0.) {
            return None;
        }
        for i in 0..n {
            a.row_mut(i).iter_mut().zip(&sizes).for_each(|(v, s)| *v /= s);
        }
        let directions = directions(&a, p..n.min(p + 16));
        let t: Vec<_> = z.iter().zip(&weights).map(|(z, w)| z * w).collect();
        let bound = 4.1e-12 * t.iter().map(|t| (1. + t.abs()).powi(2)).sum::<f64>();
        Some(Self { target: directions.matvec(&t), weights, directions, bound })
    }

    fn admits(&self, column: impl Iterator<Item = f64>) -> bool {
        let v: Vec<_> = column.zip(&self.weights).map(|(v, w)| v * w).collect();
        let v = self.directions.matvec(&v);
        let along = dot(&v, &self.target);
        !(dot(&self.target, &self.target) - along * along / dot(&v, &v) > self.bound)
    }
}

struct Solver<'a> {
    x: &'a Mat,
    cols: Columns,
    axes: Vec<Expr>,
    full: bool,
}

#[derive(Clone, Copy)]
enum Goal {
    Expression,
    Radicand,
    Wave,
}

impl Solver<'_> {
    fn solve(&self, z: &[f64], goal: Goal) -> Option<Expr> {
        match goal {
            Goal::Expression => self
                .split(z)
                .or_else(|| radicals::envelope(self, z))
                .or_else(|| poles::propose(self.x, &self.cols, z))
                .or_else(|| magnitude::propose(self, z))
                .or_else(|| sidebands::propose(self, z))
                .or_else(|| span::propose(self, z))
                .or_else(|| envelopes::propose(self, z))
                .or_else(|| layers::propose(self, z))
                .or_else(|| domain::propose(self, z)),
            Goal::Radicand => self.separate(z).or_else(|| self.reciprocal(z)),
            Goal::Wave => {
                if max_abs(z) > 1. + 1e-9 || ptp(z) < 0.25 {
                    return None;
                }
                radicals::inverse(self, z)
                    .or_else(|| resonance::simple(self, z))
                    .or_else(|| resonance::logarithmic(self, z))
                    .or_else(|| resonance::masked(self, z))
            }
        }
    }

    fn split(&self, y: &[f64]) -> Option<Expr> {
        let d = self.axes.len();
        if max_abs(y) <= 1. + 1e-9
            && let Some(law) = self.solve(y, Goal::Wave)
        {
            return Some(law);
        }
        let mut z = vec![0.; y.len()];
        for (i, u) in self.axes.iter().enumerate() {
            let a = self.cols.col(i);
            for divide in [false, true] {
                if y.iter().zip(a).all(|(t, v)| if divide { *v != 0. && t.abs() <= v.abs() * (1. + 1e-11) } else { (t - v).abs() <= 1. + 1e-11 }) {
                    for ((r, t), v) in z.iter_mut().zip(y).zip(a) {
                        *r = if divide { t / v } else { t - v };
                    }
                    if let Some(inner) = self.solve(&z, Goal::Wave) {
                        let law = if divide { u * inner } else { u + inner };
                        if accepts(&self.cols, y, &law) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        let mut shifts = Vec::new();
        for i in 0..d {
            let a = self.cols.col(i);
            for j in 0..d {
                let b = self.cols.col(j);
                for op in [0i64, 1, -1, 2, -2] {
                    if (0..=1).contains(&op) && j > i {
                        continue;
                    }
                    let mut score = 0.;
                    let mut positive = true;
                    for k in 0..y.len() {
                        let base = if op == 0 { a[k] * b[k] } else { a[k] + op as f64 * b[k] };
                        let r = y[k] - base;
                        if r < 0. {
                            positive = false;
                            break;
                        }
                        score += r.ln_1p();
                    }
                    if positive {
                        shifts.push((score, i, j, op));
                    }
                }
            }
        }
        shifts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for (_, i, j, k) in shifts.into_iter().take(if self.full { 4 } else { 2 }) {
            let (a, b) = (&self.axes[i], &self.axes[j]);
            let base = if k == 0 { a * b } else { a + k * b };
            for ((r, t), v) in z.iter_mut().zip(y).zip(self.cols.eval(&base)) {
                *r = (t - v).powi(2);
            }
            if let Some(inner) = self.solve(&z, Goal::Radicand) {
                let law = base + inner.sqrt();
                if accepts(&self.cols, y, &law) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn separate(&self, z: &[f64]) -> Option<Expr> {
        let pivot = (0..z.len()).max_by(|&i, &j| z[i].total_cmp(&z[j]))?;
        let peak = z[pivot];
        if peak < 3. || z.iter().filter(|v| **v < 1.5).count() < z.len() / 3 {
            return None;
        }
        let mut roots = vec![Expr::one()];
        roots.extend(self.axes.iter().enumerate().filter(|&(i, _)| self.cols.col(i).iter().all(|v| *v > 0.)).map(|(_, u)| u.sqrt()));
        let mut divisors = Vec::new();
        for u in &self.axes {
            for v in &self.axes {
                for p in [1, 2] {
                    for w in &roots {
                        let e = u * v.powi(p) * w;
                        let values = self.cols.eval(&e);
                        if !values.contains(&0.) {
                            divisors.push((values[pivot], values, e));
                        }
                    }
                }
            }
        }
        divisors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut r = vec![0.; z.len()];
        for u in &self.axes {
            for g in [u.clone(), u.powi(2)] {
                for wave in [g.sin(), g.cos()] {
                    let w = self.cols.eval(&wave);
                    if w.contains(&0.) {
                        continue;
                    }
                    for (j, m) in self.axes.iter().enumerate() {
                        let a = self.cols.col(j);
                        for inverse in [true, false] {
                            let value = |k: usize| if inverse { a[k] / w[k] } else { a[k] * w[k] };
                            let b = value(pivot);
                            let (lo, hi) = (b / (peak + 1.0000001), b / (peak - 1.0000001));
                            let start = divisors.partition_point(|t| t.0 < lo.min(hi));
                            for (_, v, div) in divisors[start..].iter().take_while(|t| t.0 <= lo.max(hi)) {
                                if !(0..z.len()).all(|i| {
                                    r[i] = z[i] - value(i) / v[i];
                                    r[i].abs() < 1. + 1e-9
                                }) {
                                    continue;
                                }
                                if let Some(inner) = self.solve(&r, Goal::Wave) {
                                    let ratio = if inverse { m / (&wave * div) } else { m * &wave / div };
                                    return Some(inner + ratio);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn reciprocal(&self, z: &[f64]) -> Option<Expr> {
        let d = self.axes.len();
        let mut basis = self.axes.clone();
        basis.push(Expr::one());
        let design = Mat::from_fn(d + 5, d + 1, |i, j| if j == d { 1. } else { self.x[(i, j)] });
        let q = qr_complete(&design).0.t();
        let mut target = vec![0.; z.len()];
        for (i, u) in self.axes.iter().enumerate() {
            for g in [u.cos(), u.sin()] {
                let w = self.cols.eval(&g);
                for (j, m) in self.axes.iter().enumerate() {
                    for (k, v) in self.axes.iter().enumerate() {
                        if i != j && i != k {
                            continue;
                        }
                        for sign in [1i64, -1] {
                            let obs = |r| 1. / (z[r] / self.x[(r, j)] - sign as f64 * self.x[(r, k)] * w[r]);
                            let sample = &mut target[..d + 5];
                            for (r, t) in sample.iter_mut().enumerate() {
                                *t = obs(r);
                            }
                            let bound = 1e-7 * norm(sample);
                            if !q.row_iter().skip(d + 1).all(|q| dot(q, sample).abs() < bound) {
                                continue;
                            }
                            for (r, t) in target.iter_mut().enumerate().skip(d + 5) {
                                *t = obs(r);
                            }
                            if let Some(den) = linear(&self.cols, &target, &basis) {
                                let law = m * (sign * &(v * &g) + Expr::one() / den);
                                if accepts(&self.cols, z, &law) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64], full: bool, expand: impl FnOnce() -> (Mat, Vec<f64>)) -> Option<Expr> {
    if !(32..=128).contains(&x.rows()) || !(2..=8).contains(&x.cols()) || max_abs(x.as_slice()) > 1e6 || max_abs(y) < 1e-30 || ptp(y) == 0. {
        return None;
    }
    let s = Solver { x, cols: Columns::new(x), axes: Expr::inputs(x.cols()), full };
    if max_abs(y) < 1e30
        && let Some(law) = s.solve(y, Goal::Expression)
    {
        return Some(law);
    }
    growth::propose(&s, y, expand)
}
