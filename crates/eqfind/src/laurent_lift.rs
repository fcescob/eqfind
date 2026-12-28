use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq_gelsy, max_abs, median, ptp, qr, qr_complete};
use eqfind_core::{Columns, Expr, Mat, Num};
use std::cell::OnceCell;

const DIM: usize = 8;
const CHECKS: usize = 4;
type Powers = [i8; DIM];

fn product(p: Powers) -> Expr {
    Expr::product(p.into_iter().enumerate().filter(|&(_, v)| v != 0).map(|(i, v)| Expr::sym(i).powi(v.into())))
}

fn simple(t: f64, tol: f64) -> Option<Expr> {
    let q = limit_denominator(t, 32)?;
    ((q.to_f64() - t).abs() <= tol).then(|| Expr::num(Num::Rat(q)))
}

fn number(t: f64) -> Expr {
    simple(t, (1e-12 * t.abs()).min(1e-10)).unwrap_or_else(|| Expr::float(t))
}

const TOLERANCE: f64 = 1e-10;

fn solve(mut a: Mat, b: &[f64]) -> Option<Vec<f64>> {
    let scales = a.col_norms();
    if !scales.iter().all(|v| v.is_normal()) || !all_finite(b) {
        return None;
    }
    let d = a.cols();
    for r in a.as_mut_slice().chunks_exact_mut(d) {
        for (u, s) in r.iter_mut().zip(&scales) {
            *u /= s;
        }
    }
    let fit = lstsq_gelsy(&a, b, Some(1e-13)).ok()?;
    let tol = TOLERANCE * max_abs(b);
    if fit.rank != d || a.row_iter().zip(b).any(|(r, t)| (dot(r, &fit.x) - t).abs() > tol) {
        return None;
    }
    let mut c = fit.x;
    for (v, s) in c.iter_mut().zip(scales) {
        *v /= s;
    }
    all_finite(&c).then_some(c)
}

fn contrast(u: &[f64], v: &mut [f64]) -> f64 {
    let c = dot(u, v) / dot(u, u);
    for (b, a) in v.iter_mut().zip(u) {
        *b -= c * a;
    }
    c
}

struct Lift<'a> {
    cols: &'a Columns,
    y: &'a [f64],
    z: &'a [f64],
    square: bool,
}

impl Lift<'_> {
    fn finish(&self, law: Expr) -> Option<Expr> {
        let e = if !self.square {
            law
        } else if self.y[0] < 0. {
            -law.sqrt()
        } else {
            law.sqrt()
        };
        let v = predict(&e, self.cols)?;
        if fvu(&v, self.y)? > 1e-22 {
            return None;
        }
        let floor = 1e-12 * median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        v.iter().zip(self.y).all(|(&p, &t)| (p - t).abs() <= 1e-10 * t.abs() + floor && (!t.is_normal() || p.signum() == t.signum())).then_some(e)
    }

    fn affine(&self, m: Expr, pole: bool, support: usize, span: &OnceCell<Mat>) -> Option<Expr> {
        let mut values = predict(&m, self.cols)?;
        if pole {
            for (v, z) in values.iter_mut().zip(self.z) {
                *v *= z;
            }
        }
        let width = self.cols.dimension() + 1;
        let element = |i: usize, j: usize| {
            let k = j % width;
            let x = if k == 0 { 1. } else { self.cols.col(k - 1)[i] };
            if j < width { x } else { x * self.z[i] }
        };
        let span = span.get_or_init(|| qr(&Mat::from_fn(self.y.len(), support, element)).0.t());
        let mut rest = values.clone();
        for q in span.row_iter() {
            axpy(-dot(q, &rest), q, &mut rest);
        }
        if max_abs(&rest) > 1.01 * TOLERANCE * max_abs(&values) {
            return None;
        }
        let mut ids: Vec<_> = (0..support).collect();
        let fit = |ids: &[usize]| {
            let a = Mat::from_fn(self.y.len(), ids.len(), |i, j| element(i, ids[j]));
            solve(a, &values)
        };
        let mut c = fit(&ids)?;
        let size = max_abs(&values);
        ids.retain(|&j| (0..self.y.len()).any(|i| (c[j] * element(i, j)).abs() > size * 1e-11));
        if ids.is_empty() {
            return None;
        }
        if ids.len() < support {
            c = fit(&ids)?;
        }
        let scale = ids.iter().position(|&i| i >= width).map_or(1., |k| c[k]);
        if !scale.is_normal() {
            return None;
        }
        let part = |den| {
            Expr::sum(ids.iter().zip(&c).filter(|&(&i, _)| (i >= width) == den).map(|(&i, &v)| {
                let k = i % width;
                if k == 0 { number(v / scale) } else { number(v / scale) * Expr::sym(k - 1) }
            }))
        };
        let (p, d, t) = (part(false), part(true), number(1. / scale) * m);
        if pole {
            self.finish(p / (t - d))
        } else if !d.is_zero() {
            self.finish((t - p) / d)
        } else {
            None
        }
    }

    fn shadow(&self, p: Powers, i: usize, j: usize, power: i32) -> Option<Expr> {
        let m = product(p);
        let mv = predict(&m, self.cols)?;
        let n = self.z.len();
        let u: Vec<_> = self.cols.col(i).iter().map(|t| t.powi(power)).collect();
        let mut v: Vec<_> = self.cols.col(j).iter().map(|t| t.powi(power)).collect();
        let center = contrast(&u, &mut v);
        let mut design = Mat::zeros(n, 5);
        for k in 0..n {
            let (a, b, w) = (u[k], v[k], mv[k]);
            design.row_mut(k).copy_from_slice(&[a, b, w * a * a, w * a * b, w * b * b]);
        }
        let c = solve(design, self.z)?;
        let (a, b) = (c[0] - c[1] * center, c[1]);
        let u = Expr::sym(i).powi(power.into());
        let v = Expr::sym(j).powi(power.into());
        if let Some(q) = simple(b / a, 1e-4) {
            let h = &u + q * &v;
            if let Some(values) = predict(&h, self.cols) {
                let design = Mat::from_fn(n, 2, |k, l| if l == 0 { values[k] } else { mv[k] * values[k].powi(2) });
                if let Some(g) = solve(design, self.z)
                    && let Some(e) = self.finish(number(g[0]) * &h + number(g[1]) * &m * h.powi(2))
                {
                    return Some(e);
                }
            }
        }
        let c0 = c[2] - center * (c[3] - center * c[4]);
        let c1 = c[3] - 2. * center * c[4];
        let q = number(c0) * u.powi(2) + number(c1) * &v * &u + number(c[4]) * v.powi(2);
        self.finish(number(a) * u + number(b) * v + &m * q)
    }
}

struct Bank {
    terms: Vec<Powers>,
    values: Mat,
    divisors: usize,
    roots: Mat,
    axis: [[usize; 4]; DIM],
}

impl Bank {
    fn new(cols: &Columns, n: usize) -> Self {
        let d = cols.dimension();
        let mut terms = vec![[0; DIM]];
        let mut data = vec![1.; n];
        for i in 0..d {
            let mut p = [0; DIM];
            p[i] = 1;
            terms.push(p);
            let unit = max_abs(&cols.col(i)[..n]).max(f64::MIN_POSITIVE);
            data.extend(cols.col(i)[..n].iter().map(|x| x / unit));
        }
        let mut add = |a: usize, b: usize| {
            let id = terms.len();
            terms.push(std::array::from_fn(|k| terms[a][k] + terms[b][k]));
            for k in 0..n {
                data.push(data[a * n + k] * data[b * n + k]);
            }
            id
        };
        let mut pair = [[0; DIM]; DIM];
        for (i, row) in pair.iter_mut().enumerate().take(d) {
            for (j, p) in row[..=i].iter_mut().enumerate() {
                *p = add(i + 1, j + 1);
            }
        }
        let divisors = 1 + d + d * (d + 1) / 2;
        let mut cube = [0; DIM];
        for (i, row) in pair.iter().enumerate().take(d) {
            for (j, &p) in row[..=i].iter().enumerate() {
                for k in 0..=j {
                    let id = add(p, k + 1);
                    if k == i {
                        cube[i] = id;
                    }
                }
            }
        }
        let mut axis = [[0; 4]; DIM];
        for i in 0..d {
            let a = pair[i][i];
            axis[i] = [i + 1, a, cube[i], add(a, a)];
            for j in 0..i {
                for p in 1..=4 {
                    for q in 1..=4 {
                        if (4..=6).contains(&(p + q)) {
                            add(axis[i][p - 1], axis[j][q - 1]);
                        }
                    }
                }
            }
        }
        let values = Mat::from_vec(terms.len(), n, data);
        let roots = Mat::from_fn(cube[d - 1] + 1, n, |i, j| values[(i, j)].abs().sqrt());
        Self { values, terms, divisors, roots, axis }
    }

    fn search(&self, lift: &Lift, q: &Mat, half: bool, support: usize) -> Option<Expr> {
        let values = if half { &self.roots } else { &self.values };
        let n = values.cols();
        let start = lift.cols.dimension() + 1;
        let scale = max_abs(&lift.z[..n]);
        let mut tests = Mat::zeros(n, 2 * CHECKS * self.divisors);
        for j in 0..self.divisors {
            if values.row(j).contains(&0.) {
                continue;
            }
            for i in 0..n {
                let inv = values[(j, i)].recip();
                let z = lift.z[i] / scale;
                let row = &mut tests.row_mut(i)[2 * CHECKS * j..];
                for k in 0..CHECKS {
                    let axis = if k == 0 { start } else { support + k - 1 };
                    row[k] = q[(i, axis)] * inv;
                    row[CHECKS + k] = row[k] * z;
                }
            }
        }
        let signatures = values.matmul(&tests);
        let span = OnceCell::new();
        for (i, row) in signatures.row_iter().enumerate() {
            for (j, s) in row.as_chunks::<CHECKS>().0.iter().enumerate() {
                if s[0].abs() <= 1e-13 || s[1].abs() > 1e-7 * s[0].abs() || dot(&s[1..], &s[1..]) > 1e-14 * s[0] * s[0] {
                    continue;
                }
                let p = self.terms[i];
                let r = self.terms[j / 2];
                let linear = if half { self.axis[..start - 1].iter().any(|a| a[1] == i) } else { i < start };
                let in_basis = i == 0 || (linear && (j == 0 || support == 2 * start));
                if (j < 2 && in_basis) || p.iter().zip(r).any(|(&u, v)| u * v != 0) {
                    continue;
                }
                let m = product(std::array::from_fn(|k| p[k] - r[k]));
                if let Some(e) = lift.affine(if half { m.sqrt() } else { m }, j % 2 == 1, support, &span) {
                    return Some(e);
                }
            }
        }
        None
    }

    fn shadows(&self, lift: &Lift) -> Option<Expr> {
        const N: usize = 8;
        let d = lift.cols.dimension();
        let cap = 4 * d * (2 * d - 1);
        let mut powers: Vec<Powers> = Vec::with_capacity(cap);
        let mut data = Vec::with_capacity(cap * N);
        let axes = &self.axis[..d];
        for &i in axes.iter().flatten() {
            let p = self.terms[i];
            for j in std::iter::once(0).chain(axes.iter().flat_map(|ids| ids[..2].iter().copied())) {
                let r = self.terms[j];
                if p.iter().zip(r).any(|(&a, b)| a * b != 0) || self.values.row(j)[..N].contains(&0.) {
                    continue;
                }
                powers.push(std::array::from_fn(|k| p[k] - r[k]));
                data.extend((0..N).map(|k| self.values[(i, k)] / self.values[(j, k)]));
            }
        }
        let carriers = Mat::from_vec(powers.len(), N, data);
        let mut pairs = Vec::with_capacity(d * (d - 1));
        let mut tests = Mat::zeros(N, 9 * d * (d - 1));
        for i in 0..d {
            for j in 0..i {
                for power in 1..=2 {
                    let u: [f64; N] = std::array::from_fn(|k| self.values[(i + 1, k)].powi(power));
                    let mut r: [f64; N] = std::array::from_fn(|k| self.values[(j + 1, k)].powi(power));
                    contrast(&u, &mut r);
                    let span = max_abs(&r);
                    if !span.is_normal() {
                        continue;
                    }
                    for t in &mut r {
                        *t /= span;
                    }
                    let a = Mat::from_fn(N, 3, |k, l| [u[k], r[k], lift.z[k]][l]);
                    let (q, _) = qr_complete(&a);
                    let start = 9 * pairs.len();
                    pairs.push((i, j, power));
                    for k in 0..N {
                        for l in 0..3 {
                            let h = q[(k, l + 3)];
                            tests[(k, start + l)] = h * u[k] * u[k];
                            tests[(k, start + l + 3)] = h * u[k] * r[k];
                            tests[(k, start + l + 6)] = h * r[k] * r[k];
                        }
                    }
                }
            }
        }
        let projections = carriers.matmul(&tests);
        for (p, row) in powers.into_iter().zip(projections.row_iter()) {
            for (&(i, j, power), m) in pairs.iter().zip(row.as_chunks::<9>().0) {
                if p[i] != 0 || p[j] != 0 {
                    continue;
                }
                let &[a, b, c, d, e, f, g, h, k] = m;
                let (x, y, z) = (e * k - f * h, f * g - d * k, d * h - e * g);
                let det = a * x + b * y + c * z;
                let area = x * x + y * y + z * z;
                let uu = d * d + e * e + f * f;
                let vv = g * g + h * h + k * k;
                if area > 1e-14 * uu * vv
                    && det * det < 1e-21 * area * (a * a + b * b + c * c + uu + vv)
                    && let Some(law) = lift.shadow(p, i, j, power)
                {
                    return Some(law);
                }
            }
        }
        None
    }
}

impl Lift<'_> {
    fn quotient(&self, u: Powers, v: Powers, envelope: Powers) -> Option<Expr> {
        let eval = |p: Powers, i: usize| p.iter().enumerate().filter(|&(_, &e)| e != 0).map(|(k, &e)| self.cols.col(k)[i].powi(e.into())).product::<f64>();
        let fit = |n| {
            let mut rhs = vec![0.; n];
            let mut design = Mat::zeros(n, 7);
            for (i, t) in rhs.iter_mut().enumerate() {
                let z = self.z[i] / eval(envelope, i);
                let a = eval(u, i);
                let b = eval(v, i);
                *t = z * a;
                let w = b / a;
                design.row_mut(i).copy_from_slice(&[1., a, b, w, z, z * b, z * w]);
            }
            solve(design, &rhs)
        };
        let coarse = fit(16)?;
        let c = fit(self.z.len())?;
        let (u, v, m) = (product(u), product(v), product(envelope));
        let w = &v / &u;
        let size = max_abs(&c[..4]);
        let shape = c.iter().enumerate().map(|(i, &t)| simple(if i < 4 { t / size } else { t }, 1e-4)).collect::<Option<Vec<_>>>();
        let law = |c: &[Expr]| {
            let p = &c[0] + &c[1] * &u + &c[2] * &v + &c[3] * &w;
            let d = &u - &c[4] - &c[5] * &v - &c[6] * &w;
            &m * p / d
        };
        if let Some(shape) = shape {
            let e = law(&shape);
            if let Some(mut vals) = predict(&e, self.cols) {
                for (p, z) in vals.iter_mut().zip(self.z) {
                    *p = z / *p;
                }
                let gain = median(&vals);
                if gain.is_normal()
                    && let Some(expr) = self.finish(number(gain) * e)
                {
                    return Some(expr);
                }
            }
        }
        if c.iter().zip(coarse).enumerate().any(|(i, (a, b))| (a - b).abs() > 1e-7 * if i < 4 { size } else { a.abs().max(1.) }) {
            return None;
        }
        let sparse =
            c.iter().enumerate().map(|(i, &v)| if v.abs() < 1e-13 * if i < 4 { size } else { 1. } { Expr::zero() } else { number(v) }).collect::<Vec<_>>();
        self.finish(law(&sparse)).or_else(|| self.finish(law(&c.into_iter().map(Expr::float).collect::<Vec<_>>())))
    }

    fn charts(&self, slopes: &[f64]) -> Option<Expr> {
        let mut powers = [0; DIM];
        let mut active = Vec::new();
        for (i, &slope) in slopes.iter().enumerate() {
            let t = if self.square { 2. * slope } else { slope };
            if t.abs() <= 8. && (t - t.round()).abs() < 0.04 {
                powers[i] = t.round() as i8;
            } else {
                active.push(i);
            }
        }
        if !(2..=3).contains(&active.len()) {
            return None;
        }
        for &i in &active {
            for &j in &active {
                if i == j {
                    continue;
                }
                let base = active.iter().copied().find(|&k| k != i && k != j);
                for p in 1..=2 {
                    for q in 1..=2 {
                        let (mut u, mut v) = ([0; DIM], [0; DIM]);
                        u[i] = p;
                        v[j] = q;
                        if let Some(k) = base {
                            u[k] = -p;
                            v[k] = -q;
                        }
                        let scale = if base.is_some() { 2 } else { 0 };
                        for r in -scale..=scale {
                            let mut envelope = powers;
                            if let Some(k) = base {
                                envelope[k] = r;
                            }
                            if let Some(e) = self.quotient(u, v, envelope) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(2..=DIM).contains(&d) || n < 40 || n != y.len() || !x.is_finite() || !all_finite(y) || ptp(y) == 0. {
        return None;
    }
    if (0..d).any(|j| x.col_iter(j).all(|t| t == x[(0, j)])) {
        let axes: Vec<_> = (0..d).filter(|&j| x.col_iter(j).any(|t| t != x[(0, j)])).collect();
        if axes.len() < 2 {
            return None;
        }
        let e = propose(&x.select_cols(&axes), y)?;
        return Some(e.substitute_inputs(&axes.into_iter().map(Expr::sym).collect::<Vec<_>>()));
    }
    let cols = Columns::new(x);
    let count = 24;
    let bank = Bank::new(&cols, count);
    let narrow = (1..=d).any(|j| ptp(bank.values.row(j)) < f64::EPSILON.sqrt().sqrt());
    let support = if narrow { d + 2 } else { 2 * (d + 1) };
    let square = y.iter().all(|t| t.signum() == y[0].signum()).then(|| y.iter().map(|t| t * t).collect::<Vec<_>>());
    let lifts = std::iter::once((y, false))
        .chain(square.as_deref().map(|s| (s, true)))
        .filter(|(z, _)| all_finite(z) && max_abs(&z[..count]) > 0.)
        .map(|(z, square)| Lift { cols: &cols, y, z, square });
    for lift in lifts.clone() {
        let z = lift.z;
        let design = Mat::from_fn(count, support, |i, j| {
            let v = bank.values[(j % (d + 1), i)];
            if j <= d { v } else { v * z[i] }
        });
        let (q, _) = qr_complete(&design);
        if let Some(e) = bank.search(&lift, &q, false, support).or_else(|| bank.search(&lift, &q, true, support)) {
            return Some(e);
        }
    }
    let logs = Mat::from_fn(n, d + 1, |i, j| if j == d { 1. } else { x[(i, j)].abs().ln() });
    let log_y: Vec<_> = y.iter().map(|u| u.abs().ln()).collect();
    let trend = (logs.is_finite() && all_finite(&log_y)).then(|| lstsq_gelsy(&logs, &log_y, Some(1e-12)).ok()).flatten();
    for lift in lifts {
        if d >= 3
            && let Some(e) = bank.shadows(&lift)
        {
            return Some(e);
        }
        if let Some(f) = &trend
            && let Some(e) = lift.charts(&f.x[..d])
        {
            return Some(e);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::values;

    fn panel(mut seed: u64, width: f64) -> Mat {
        Mat::from_fn(96, 7, |_, j| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let t = (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
            match j {
                1 => 0.,
                5 => t,
                _ => 1. + width * t,
            }
        })
    }

    fn transfer(f: impl Fn(&[f64]) -> f64) {
        let train = panel(27, 0.8);
        let test = panel(813, 1.7);
        let target = |x: &Mat| x.row_iter().map(&f).collect::<Vec<_>>();
        let law = propose(&train, &target(&train)).unwrap();
        let err = fvu(&values(&law, &test), &target(&test)).unwrap();
        assert!(err < 1e-22, "{law}: {err}");
    }

    #[test]
    fn a_one_sided_orthant_does_not_impose_even_symmetry() {
        let train = panel(111, 1.1).select_cols(&[4, 0, 3, 5]);
        let test = panel(312, 3.8).select_cols(&[4, 0, 3, 5]);
        let signed = |x: &Mat| x.row_iter().map(|r| r[1] * r[2] / r[0]).collect::<Vec<_>>();
        let law = propose(&train, &signed(&train)).unwrap();
        assert!(fvu(&values(&law, &test), &signed(&test)).unwrap() < 1e-24, "{law}");
    }

    #[test]
    fn poles_and_signed_roots_with_unrelated_columns() {
        for gain in [1.23e-12, 3.376e10] {
            transfer(|x| gain * (2.63 * x[0] - 1.42 + 0.09 * x[6]) / (1. + 0.1234 * (x[3] * x[0] * x[2] / x[4]).sqrt()));
            transfer(|x| -gain * (2.75 * x[0] + 1.67e-3 * x[2].powi(3) * x[3].powi(2) / (x[4] * x[6])).sqrt());
        }
        transfer(|x| (x[4] + 0.173 * x[0].powi(2) * x[6].powi(3)) / (x[2] + 0.27 * x[3]));
    }

    #[test]
    fn nonseparable_shadow_and_permuted_scale() {
        transfer(|x| {
            let (u, v) = (x[2], x[3]);
            (1.315 * v + 2.64 * u + x[0].powi(3) / x[6] * (2.234 * v * v + 1.68 * u * v + 0.055 * u * u)).sqrt()
        });
        transfer(|x| {
            let u = (x[3] / x[4]).powi(2);
            let v = x[2] / x[4];
            (x[4] * (1.636 + 0.72 * u + 1.5 * v + 2. * v / u) / (u + 0.26 + 3.1 * v + 1.5 * v / u)).sqrt()
        });
    }

    #[test]
    fn near_proportional_axes_reveal_a_shared_direction() {
        let mut train = panel(971, 0.9);
        for i in 0..train.rows() {
            train[(i, 0)] = 0.08 + 1e-7 * train[(i, 0)];
            train[(i, 4)] = 1. + 2e-7 * train[(i, 4)];
        }
        let target = |x: &Mat| {
            x.row_iter()
                .map(|r| {
                    let h = r[4].powi(2) + 1.5 * r[0].powi(2);
                    (0.76 * h + 0.38 * r[2].powi(3) / r[3] * h * h).sqrt()
                })
                .collect::<Vec<_>>()
        };
        let law = propose(&train, &target(&train)).unwrap();
        let test = panel(812, 1.2);
        assert!(fvu(&values(&law, &test), &target(&test)).unwrap() < 1e-22, "{law}");
    }

    #[test]
    fn squaring_must_not_erase_a_sign_change() {
        let x = panel(17, 1.);
        let mut y: Vec<_> = x.row_iter().map(|r| (r[2] + r[3] * r[4] / r[0]).sqrt()).collect();
        y[76] *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}
