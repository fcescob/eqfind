use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, allclose, axpy, dot, lstsq_gelsy, max_abs, median, norm, qr_complete, qr_r};
use eqfind_core::{Columns, Expr, Mat};

mod distances;
#[cfg(test)]
mod tests;

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
}

impl Panel<'_> {
    fn emit(&self, build: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        let cols = Columns::new(self.x);
        let atol = 1e-12 * median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        [constant as fn(f64) -> Expr, Expr::float]
            .into_iter()
            .map(build)
            .find(|law| predict(law, &cols).is_some_and(|p| allclose(&p, self.y, 1e-10, atol) && fvu(&p, self.y).is_some_and(|v| v <= 1e-22)))
    }
}

fn sparse(mut a: Mat, b: &[f64]) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if scales.iter().any(|s| !(1e-100..1e100).contains(s)) {
        return None;
    }
    for row in a.as_mut_slice().chunks_exact_mut(scales.len()) {
        for (u, s) in row.iter_mut().zip(&scales) {
            *u /= s;
        }
    }
    let fit = lstsq_gelsy(&a, b, Some(1e-12)).ok()?;
    if fit.rank != a.cols() {
        return None;
    }
    let cutoff = 1e-9 * max_abs(&fit.x);
    let keep: Vec<_> = (0..a.cols()).filter(|&j| fit.x[j].abs() > cutoff).collect();
    if keep.is_empty() || keep.len() > 32 {
        return None;
    }
    let active = if keep.len() == a.cols() { a } else { a.select_cols(&keep) };
    let fit = lstsq_gelsy(&active, b, Some(1e-10)).ok()?;
    if fit.rank != keep.len() {
        return None;
    }
    let residual: Vec<_> = active.row_iter().zip(b).map(|(r, t)| t - dot(r, &fit.x)).collect();
    if norm(&residual) > 1e-8 * norm(b) {
        return None;
    }
    let delta = lstsq_gelsy(&active, &residual, Some(1e-10)).ok()?;
    let mut c = vec![0.; scales.len()];
    for ((j, u), v) in keep.into_iter().zip(fit.x).zip(delta.x) {
        c[j] = (u + v) / scales[j];
    }
    Some(c)
}

fn axes(mask: usize) -> impl Iterator<Item = usize> {
    std::iter::successors((mask != 0).then_some(mask), |m| {
        let rest = m & (m - 1);
        (rest != 0).then_some(rest)
    })
    .map(|m| m.trailing_zeros() as usize)
}

fn cycles(d: usize, n: usize) -> Vec<(usize, i32)> {
    let mut terms = vec![(0, 1)];
    for j in 0..d {
        terms.push((1 << j, 2));
        terms.push((1 << j, 4));
        for k in 0..j {
            terms.push(((1 << j) | (1 << k), 2));
        }
    }
    for order in [3, 4] {
        let old = terms.len();
        terms.extend((1usize..1 << d).filter(|m| m.count_ones() == order).map(|m| (m, 1)));
        if terms.len() + CONTRASTS > n {
            terms.truncate(old);
            break;
        }
    }
    terms
}

const CONTRASTS: usize = 10;

fn dependence(contrasts: &Mat, target: &[f64], th: &[f64], hh: Option<&[f64]>) -> Option<bool> {
    let project = |v: &[f64]| -> [f64; CONTRASTS] { std::array::from_fn(|i| dot(contrasts.row(i), v)) };
    let mut residual = project(target);
    let tolerance = 1e-8 * norm(target);
    if norm(&residual) <= tolerance {
        return Some(false);
    }
    let a = project(th);
    let aa = dot(&a, &a);
    if aa <= 1e-24 * dot(th, th) {
        return None;
    }
    axpy(-dot(&residual, &a) / aa, &a, &mut residual);
    if let Some(hh) = hh {
        let mut b = project(hh);
        axpy(-dot(&b, &a) / aa, &a, &mut b);
        let bb = dot(&b, &b);
        if bb > 1e-24 * dot(hh, hh) {
            axpy(-dot(&residual, &b) / bb, &b, &mut residual);
        }
    }
    (norm(&residual) <= tolerance).then_some(true)
}

struct Field<'a> {
    terms: &'a [(usize, i32)],
    angular: bool,
    basis: Mat,
    contrasts: Mat,
    work: &'a mut [f64],
}

impl Field<'_> {
    fn fit(&mut self, panel: &Panel<'_>, mask: usize, inverse: bool, t: &[f64], h: &[f64]) -> Option<Expr> {
        let p = self.terms.len();
        let n = t.len();
        let constant_h = inverse || mask == 0;
        let (target, rest) = self.work.split_at_mut(n);
        let (th, hh) = rest.split_at_mut(n);
        for i in 0..n {
            target[i] = t[i] * t[i];
            th[i] = t[i] * h[i];
        }
        if !constant_h {
            for (u, a) in hh.iter_mut().zip(h) {
                *u = a * a;
            }
        }
        let shifted = dependence(&self.contrasts, target, th, (!constant_h).then_some(hh))?;
        let shift = if shifted {
            let lifted = Mat::from_fn(n, p + 1 + usize::from(!constant_h), |i, j| {
                if j < p {
                    self.basis[(i, j)]
                } else if j == p {
                    th[i]
                } else {
                    hh[i]
                }
            });
            0.5 * sparse(lifted, target)?[p]
        } else {
            0.
        };
        let mut sign = 0_f64;
        for ((u, a), b) in target.iter_mut().zip(t).zip(h) {
            let v = a - shift * b;
            if v * sign < 0. {
                return None;
            }
            if v != 0. {
                sign = v.signum();
            }
            *u = v * v;
        }
        let c = sparse(self.basis.clone(), target)?;
        if c.iter().filter(|&&v| v != 0.).count() < 2
            || (!inverse
                && !self.angular
                && shift != 0.
                && mask == 0
                && c.iter().zip(self.terms).all(|(&v, &(m, power))| v == 0. || (v > 0. && (m == 0 || power != 1))))
        {
            return None;
        }
        let scale = c.iter().copied().filter(|&v| v != 0.).map(f64::abs).reduce(f64::min)?;
        let carrier = Expr::product(axes(mask).map(Expr::sym));
        panel.emit(|num| {
            let q = Expr::sum(c.iter().zip(self.terms).filter(|(v, _)| **v != 0.).map(|(&v, &(m, power))| {
                let factor = Expr::product(axes(m).map(|j| {
                    let x = Expr::sym(j);
                    if self.angular { x.cos() } else { x }
                }));
                num(v / scale) * factor.powi(power.into())
            }));
            let r = num(sign * scale.sqrt()) * q.sqrt();
            if inverse { &carrier / (num(shift) + r) } else { num(shift) + &carrier * r }
        })
    }
}

impl Panel<'_> {
    fn radicals(&self) -> Option<Expr> {
        let d = self.x.cols();
        let rows: Vec<_> = self.x.row_iter().zip(self.y).enumerate().filter(|(_, (r, y))| **y != 0. && !r.contains(&0.)).map(|(i, _)| i).collect();
        let terms = cycles(d, rows.len());
        let p = terms.len();
        let n = p + CONTRASTS;
        if rows.len() < n {
            return None;
        }
        let mut t = vec![0.; n];
        let mut h = vec![0.; n];
        let mut work = vec![0.; 3 * n];
        for angular in [false, true] {
            let x = Mat::from_fn(n, d, |i, j| {
                let v = self.x[(rows[i], j)];
                if angular { v.cos() } else { v }
            });
            let basis = Mat::from_fn(n, p, |i, j| {
                let (m, power) = terms[j];
                axes(m).map(|k| x[(i, k)]).product::<f64>().powi(power)
            });
            let q = qr_complete(&basis).0;
            let contrasts = Mat::from_fn(n - p, n, |i, j| q[(j, p + i)]);
            let mut field = Field { terms: &terms, angular, basis, contrasts, work: &mut work };
            for mask in 0..1 << d {
                for i in 0..n {
                    let r = rows[i];
                    h[i] = 1. / axes(mask).map(|j| self.x[(r, j)]).product::<f64>();
                    t[i] = self.y[r] * h[i];
                }
                for inverse in [false, true] {
                    if inverse {
                        h.fill(1.);
                        t.iter_mut().for_each(|v| *v = v.recip());
                    }
                    if (1e-50..1e50).contains(&max_abs(&t))
                        && all_finite(&t)
                        && let Some(law) = field.fit(self, mask, inverse, &t, &h)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols())
        || y.len() != x.rows()
        || y.len() < 24
        || !x.is_finite()
        || !all_finite(y)
        || max_abs(x.as_slice()) > 1e12
        || !(1e-40..1e40).contains(&max_abs(y))
        || y.iter().all(|&v| v == y[0])
    {
        return None;
    }
    let panel = Panel { x, y };
    panel.radicals().or_else(|| panel.distances())
}
