use super::{agrees, sparse};
use crate::descent::screen::{columns_of, misses};
use eqfind_core::check::predict;
use eqfind_core::constants::constant;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{QrFactor, all_finite, axpy, dot, lstsq_gelsy, max_abs, median, svd};
use eqfind_core::{Columns, Expr, Mat};

struct Sections<'a> {
    cols: Columns,
    y: &'a [f64],
    words: Vec<Vec<usize>>,
    design: Mat,
    linear: usize,
    quadratic: usize,
    contrasts: Mat,
}

impl Sections<'_> {
    fn monomial(&self, k: usize) -> Expr {
        Expr::product(self.words[k].iter().map(|&i| Expr::sym(i)))
    }

    fn poly(&self, first: usize, beta: &[f64], literal: fn(f64) -> Expr) -> Expr {
        Expr::sum(beta.iter().enumerate().filter(|(_, c)| **c != 0.).map(|(i, &c)| literal(c) * self.monomial(first + i)))
    }

    fn check(&self, build: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        [constant as fn(f64) -> Expr, Expr::float].into_iter().map(build).find(|e| agrees(e, &self.cols, self.y))
    }

    fn modulated(&self) -> Option<Expr> {
        if self.y.contains(&0.) {
            return None;
        }
        let mut atoms = vec![(Expr::one(), vec![1.; self.y.len()])];
        for (i, x) in Expr::inputs(self.cols.dimension()).into_iter().enumerate() {
            let add = |e: Expr| predict(&e, &self.cols).map(|v| (e, v));
            atoms.extend([x.clone(), x.sin(), x.cos()].into_iter().filter_map(add));
            if max_abs(self.cols.col(i)) < 36. {
                atoms.extend([x.exp(), (-&x).exp()].into_iter().filter_map(add));
            }
            if self.cols.col(i).iter().all(|v| *v > 0.) {
                atoms.extend([x.sqrt(), x.log()].into_iter().filter_map(add));
            }
        }
        let mut a = vec![0.; self.y.len()];
        let mut u = vec![0.; self.y.len()];
        const POWERS: [i32; 4] = [1, 2, -1, -2];
        let raised = POWERS.map(|p| Mat::from_fn(atoms.len(), self.y.len(), |i, r| atoms[i].1[r].powi(p)));
        let squares = raised.each_ref().map(|m| m.map(|t| t * t));
        for (i, (left, v)) in atoms.iter().enumerate() {
            for ((x, w), t) in a.iter_mut().zip(v).zip(self.y) {
                *x = w / t;
            }
            let traces: [_; 4] = std::array::from_fn(|k| {
                let power: Vec<_> = a.iter().map(|t| t.powi(POWERS[k])).collect();
                let weighted: Vec<_> = power.iter().zip(self.contrasts.row(0)).map(|(t, q)| t * q).collect();
                let square: Vec<_> = power.iter().map(|t| t * t).collect();
                (raised[k].matvec(&weighted), squares[k].matvec(&square))
            });
            for (j, (right, w)) in atoms[..=i].iter().enumerate() {
                for (power, (trace, size)) in POWERS.into_iter().zip(&traces) {
                    if trace[j] * trace[j] > 4e-18 * size[j] {
                        continue;
                    }
                    for ((b, x), y) in u.iter_mut().zip(&a).zip(w) {
                        let t = x * y;
                        *b = match power {
                            1 => t,
                            2 => t * t,
                            -1 => 1. / t,
                            _ => 1. / (t * t),
                        };
                    }
                    let size = dot(&u, &u);
                    if !size.is_normal() || self.contrasts.row_iter().take(6).any(|q| dot(&u, q).powi(2) > 1e-18 * size) {
                        continue;
                    }
                    let Some(beta) = sparse(self.design.clone(), &u) else { continue };
                    let raw = left * right;
                    let envelope = if power % 2 == 0 && a[0] * w[0] < 0. { -raw } else { raw };
                    if let Some(law) = self.check(|f| &envelope * self.poly(0, &beta, f).powr(-i128::from(power.signum()), i128::from(power.abs()))) {
                        return Some(law);
                    }
                }
            }
        }
        for (envelope, values) in &atoms {
            for inverse in [true, false] {
                for ((u, v), t) in a.iter_mut().zip(values).zip(self.y) {
                    *u = if inverse { v / t } else { t / v };
                }
                if all_finite(&a)
                    && let Some(law) = self.conjugate(&a, envelope, inverse)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn conjugate(&self, w: &[f64], envelope: &Expr, inverse: bool) -> Option<Expr> {
        let w2: Vec<_> = w.iter().map(|t| t * t).collect();
        if !all_finite(&w2) {
            return None;
        }
        let a = Mat::from_fn(w.len(), self.linear, |i, j| 2. * w[i] * self.design[(i, j)]);
        let b = self.contrasts.matvec(&w2);
        let h = self.contrasts.matmul(&a);
        if misses(&h, &b, 1e-8 * dot(&w2, &w2).sqrt()) {
            return None;
        }
        let pilot = lstsq_gelsy(&h, &b, Some(1e-11)).ok()?;
        if pilot.rank != self.linear || h.row_iter().zip(&b).map(|(r, t)| (dot(r, &pilot.x) - t).powi(2)).sum::<f64>() > 1e-16 * dot(&w2, &w2) {
            return None;
        }
        let p = self.words.len();
        let full = Mat::from_fn(w.len(), p + self.linear, |i, j| if j < p { self.design[(i, j)] } else { a[(i, j - p)] });
        let beta = sparse(full, &w2)?;
        let negative =
            w.iter().zip(self.design.row_iter()).map(|(t, r)| t - dot(&r[..self.linear], &beta[p..])).max_by(|a, b| a.abs().total_cmp(&b.abs()))? < 0.;
        self.check(|f| {
            let l = self.poly(0, &beta[p..], f);
            let root = (self.poly(0, &beta[..p], f) + l.powi(2).expand()).sqrt();
            let value = if negative { l - root } else { l + root };
            if inverse { envelope / value } else { envelope * value }
        })
    }

    fn displaced(&self) -> Option<Expr> {
        let mut factors = Vec::new();
        for i in 0..self.cols.dimension() {
            for p in 1..=3 {
                let a: Vec<_> = self.cols.col(i).iter().map(|v| v.powi(p)).collect();
                factors.push((i, Expr::sym(i).powi(p.into()), a));
            }
        }
        let mut data = Mat::zeros(self.y.len(), 3);
        let mut q = Mat::zeros(3, 8);
        for (i, (j, a, u)) in factors.iter().enumerate() {
            for (k, b, v) in &factors[..=i] {
                if j == k && a != b {
                    continue;
                }
                let single = j == k;
                for (r, row) in data.as_mut_slice().as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let t = if single { u[r] } else { u[r] * v[r] };
                    let z = t * self.y[r];
                    row.copy_from_slice(&[z * z, t * z, t * t]);
                }
                for (k, h) in self.contrasts.row_iter().take(8).enumerate() {
                    let mut s = [0.; 3];
                    for (r, &w) in data.row_iter().zip(h) {
                        for z in 0..3 {
                            s[z] += r[z] * w;
                        }
                    }
                    for z in 0..3 {
                        q[(z, k)] = s[z];
                    }
                }
                let mut signal = q.row(1).to_vec();
                let c = q.row(2);
                let den = dot(c, c);
                if den > 1e-18 * data.col_iter(2).map(|z| z * z).sum::<f64>() {
                    axpy(-dot(c, &signal) / den, c, &mut signal);
                }
                let size = dot(&signal, &signal);
                if !size.is_normal() {
                    continue;
                }
                let offset = 0.5 * dot(&signal, q.row(0)) / size;
                if !offset.is_finite() {
                    continue;
                }
                let gap = (0..8).map(|r| (q[(0, r)] - offset * (2. * q[(1, r)] - offset * q[(2, r)])).powi(2)).sum::<f64>();
                if gap > 1e-16 * data.col_iter(0).map(|z| z * z).sum::<f64>() {
                    continue;
                }
                let t: Vec<_> = data.col_iter(2).zip(self.y).map(|(m, y)| m * (y - offset).powi(2)).collect();
                let Some(beta) = sparse(self.design.clone(), &t) else { continue };
                let mut m = if single { a.clone() } else { a * b };
                if (self.y[0] - offset) * u[0] * (if single { 1. } else { v[0] }) < 0. {
                    m = -m;
                }
                if let Some(law) = self.check(|f| f(offset) + self.poly(0, &beta, f).sqrt() / &m) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn shared(&self) -> Option<Expr> {
        let n = self.y.len();
        let mut ranking = Vec::new();
        for j in self.linear..self.words.len() {
            let (mut peak, mut sum) = (0.0_f64, 0.);
            for (x, y) in self.design.col_iter(j).zip(self.y) {
                let z = x * y;
                peak = peak.max(z.abs());
                sum += z * z;
            }
            if sum.is_normal() {
                ranking.push((peak * peak / sum, j));
            }
        }
        ranking.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, k) in ranking.iter().take(8) {
            let first = if self.words[k].len() == 2 { self.linear } else { 1 };
            let width = self.quadratic - first;
            let r = width + self.linear;
            if r + 4 > self.contrasts.rows() {
                continue;
            }
            let c = Mat::from_fn(n, r, |i, j| {
                let z = if j < width { self.design[(i, first + j)] } else { self.design[(i, j - width)] * self.y[i] };
                self.design[(i, k)] * z
            });
            let mut projected = self.contrasts.matmul(&c);
            let scales = projected.col_norms();
            if scales.iter().any(|s| !s.is_normal()) {
                continue;
            }
            for row in projected.as_mut_slice().chunks_exact_mut(r) {
                for (v, s) in row.iter_mut().zip(&scales) {
                    *v /= s;
                }
            }
            let Ok(svd) = svd(&projected) else { continue };
            if svd.s[r - 1] > 1e-9 || svd.s[r - 2] < 1e-7 {
                continue;
            }
            let mut line: Vec<_> = (width..r).map(|j| svd.vt[(r - 1, j)] / scales[j]).collect();
            let anchor = (0..self.linear).max_by(|&i, &j| line[i].abs().total_cmp(&line[j].abs()))?;
            let scale = line[anchor].abs();
            if !scale.is_normal() {
                continue;
            }
            let free: Vec<_> = (0..self.linear).filter(|&j| j != anchor && line[j].abs() > 1e-8 * scale).collect();
            let p = self.words.len();
            let design = Mat::from_fn(n, p + width + free.len(), |i, j| {
                if j < p {
                    self.design[(i, j)]
                } else if j < p + width {
                    c[(i, j - p)]
                } else {
                    -c[(i, width + free[j - p - width])]
                }
            });
            let Some(beta) = sparse(design, &c.col(width + anchor)) else { continue };
            line.fill(0.);
            line[anchor] = 1.;
            for (j, &v) in free.into_iter().zip(&beta[p + width..]) {
                line[j] = v;
            }
            let m = self.monomial(k);
            if let Some(law) = self.check(|f| (self.poly(0, &beta[..p], f) / &m + self.poly(first, &beta[p..p + width], f)) / self.poly(0, &line, f)) {
                return Some(law);
            }
        }
        None
    }
}

pub(crate) fn sections(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 128 || n != y.len() || !(2..=10).contains(&d) || max_abs(x.as_slice()) > 1e3 || !all_finite(y) || !(1e-24..=1e24).contains(&max_abs(y)) {
        return None;
    }
    let mut words = vec![Vec::new()];
    words.extend(combinations_with_replacement(d, 1));
    let linear = words.len();
    words.extend(combinations_with_replacement(d, 2));
    let quadratic = words.len();
    words.extend(combinations_with_replacement(d, 3));
    let p = words.len();
    let checks = 8.max(linear + 4);
    if n < p + checks {
        return None;
    }
    let peaked = max_abs(y) > 8. * median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let rows = if peaked { n.min(p + quadratic + linear + 6) } else { p + checks };
    let x = x.slice_rows(0, rows);
    let design = Mat::from_fn(rows, p, |i, j| words[j].iter().map(|&k| x[(i, k)]).product());
    let qr = QrFactor::new(&design);
    let r = qr.r();
    if design.col_norms().iter().enumerate().any(|(i, s)| r[(i, i)].abs() <= 1e-11 * s) {
        return None;
    }
    let contrasts = columns_of(&qr, p..rows);
    let sections = Sections { cols: Columns::new(&x), y: &y[..rows], words, design, linear, quadratic, contrasts };
    if peaked { sections.shared().or_else(|| sections.displaced()) } else { None }.or_else(|| sections.modulated())
}
