use eqfind_core::Mat;
use eqfind_core::linalg::lstsq_gelsy;

use crate::kernels::{add, add_measured, add_pair, dots, dots_pair, peak};
use crate::support::Cols;

const GROUP: usize = 4;
const MARGIN: f64 = 2.;
const LARGE: f64 = 1e100;
const SMALL: f64 = 1e-100;
const NEGLIGIBLE: f64 = 1e-290;

fn rescale(most: f64) -> f64 {
    if most > LARGE || (most < SMALL && most > 0.) { 2f64.powi(-(most.log2().round() as i32)) } else { 1. }
}

#[inline(always)]
fn weights<const G: usize>(tau: &[f64], within: &[[f64; GROUP]; GROUP], dots: [f64; G]) -> [f64; G] {
    let mut m = [0f64; G];
    for i in 0..G {
        let seen = (0..i).fold(dots[i], |d, l| d + m[l] * within[i][l]);
        m[i] = -tau[i] * seen;
    }
    m
}

#[inline(always)]
fn members<const G: usize>(v: &[f64], rows: usize, top: usize) -> [&[f64]; G] {
    let mut parts = v[top * rows..(top + G) * rows].chunks_exact(rows).map(|column| &column[top..]);
    [(); G].map(|()| parts.next().expect("the group's reflectors are stored"))
}

#[inline(always)]
fn reflect<const G: usize>(v: &[f64], rows: usize, top: usize, tau: &[f64], within: &[[f64; GROUP]; GROUP], target: &mut [f64]) {
    let vectors = members::<G>(v, rows, top);
    let target = &mut target[top..];
    add(&vectors, weights(&tau[top..], within, dots(&vectors, target)), target);
}

#[inline(always)]
fn reduce<const G: usize>(v: &[f64], rows: usize, top: usize, tau: &[f64], within: &[[f64; GROUP]; GROUP], column: &mut [f64]) -> (f64, [[f64; 2]; GROUP]) {
    let vectors = members::<G>(v, rows, top);
    let target = &mut column[top..];
    let (square, along) = add_measured(&vectors, weights(&tau[top..], within, dots(&vectors, target)), target, G + 1);
    let mut met = [[0.; 2]; GROUP];
    for i in 0..G {
        met[i] = [vectors[i][G], along[i]];
    }
    (square, met)
}

fn packed(j: usize) -> usize {
    j * (j + 1) / 2
}

fn inverted(triangle: &[f64]) -> usize {
    (0..).find(|&j| packed(j) >= triangle.len()).expect("triangular numbers are unbounded")
}

fn extend_inverse(inverse: &mut Vec<f64>, column: &[f64]) -> bool {
    let j = column.len() - 1;
    let pivot = column[j];
    if pivot == 0. {
        return false;
    }
    inverse.resize(packed(j + 1), 0.);
    let (earlier, new) = inverse.split_at_mut(packed(j));
    for (k, &entry) in column[..j].iter().enumerate() {
        let factor = -entry / pivot;
        for (o, e) in new.iter_mut().zip(&earlier[packed(k)..packed(k + 1)]) {
            *o += factor * e;
        }
    }
    new[j] = 1. / pivot;
    true
}

pub(crate) struct Tall {
    rows: usize,
    v: Vec<f64>,
    tau: Vec<f64>,
    within: Vec<[[f64; GROUP]; GROUP]>,
    r: Vec<f64>,
    inverse: Vec<f64>,
    scratch: Vec<f64>,
    unit: f64,
}

impl Tall {
    pub(crate) fn new() -> Tall {
        Tall { rows: 0, v: Vec::new(), tau: Vec::new(), within: Vec::new(), r: Vec::new(), inverse: Vec::new(), scratch: Vec::new(), unit: 1. }
    }

    pub(crate) fn load(&mut self, a: &Cols) -> bool {
        self.rows = a.rows();
        assert!(a.cols() <= a.rows(), "more columns than rows");
        self.v.clear();
        self.tau.clear();
        self.within.clear();
        self.r.clear();
        self.inverse.clear();
        self.unit = 1.;
        self.v.extend_from_slice(a.as_slice());
        self.commit()
    }

    pub(crate) fn stage_scaled(&mut self, a: &Cols, columns: &[usize], scale: &[f64]) {
        assert_eq!(scale.len(), self.rows, "one scale per row");
        for &c in columns {
            self.v.extend(a.col(c).iter().zip(scale).map(|(x, s)| x * s));
        }
    }

    pub(crate) fn stage(&mut self, column: &[f64]) {
        assert_eq!(column.len(), self.rows, "one entry per row");
        self.v.extend_from_slice(column);
    }

    fn sweep(&mut self, top: usize, from: usize) {
        let n = self.rows;
        let (done, waiting) = self.v.split_at_mut(from * n);
        let vectors = members::<GROUP>(done, n, top);
        let (tau, within) = (&self.tau[top..], &self.within[top / GROUP]);
        let mut columns = waiting.chunks_exact_mut(n);
        while let Some(first) = columns.next() {
            let first = &mut first[top..];
            match columns.next() {
                Some(second) => {
                    let second = &mut second[top..];
                    let d = dots_pair(&vectors, [first, second]);
                    add_pair(&vectors, [weights(tau, within, d[0]), weights(tau, within, d[1])], first, second);
                }
                None => add(&vectors, weights(tau, within, dots(&vectors, first)), first),
            }
        }
    }

    fn reflector(&mut self, j: usize) {
        let n = self.rows;
        let (top, slot) = (j - j % GROUP, j % GROUP);
        if slot == 0 {
            self.within.push([[0.; GROUP]; GROUP]);
        }
        let (earlier, rest) = self.v.split_at_mut(j * n);
        let column = &mut rest[..n];
        let products = &mut self.within[top / GROUP];
        let (square, met) = match slot {
            0 => (dots(&[&column[j + 1..]], &column[j + 1..])[0], [[0.; 2]; GROUP]),
            1 => reduce::<1>(earlier, n, top, &self.tau, products, column),
            2 => reduce::<2>(earlier, n, top, &self.tau, products, column),
            _ => reduce::<3>(earlier, n, top, &self.tau, products, column),
        };
        let (alpha, below) = (column[j], square.sqrt());
        self.r.extend_from_slice(&column[..=j]);
        column[top..j].fill(0.);
        column[j] = 1.;
        let size = alpha.hypot(below);
        let (tau, scale) = if below == 0. || size < NEGLIGIBLE {
            (0., 0.)
        } else {
            let beta = -size.copysign(alpha);
            let scale = 1. / (alpha - beta);
            column[j + 1..].iter_mut().for_each(|x| *x *= scale);
            *self.r.last_mut().expect("the head was just stored") = beta;
            ((beta - alpha) / beta, scale)
        };
        for (product, [on_diagonal, along]) in products[slot].iter_mut().zip(met) {
            *product = on_diagonal + scale * along;
        }
        self.tau.push(tau);
    }

    pub(crate) fn commit(&mut self) -> bool {
        let n = self.rows;
        let (first, end) = (self.tau.len(), self.v.len().checked_div(n).unwrap_or(0));
        assert!(end <= n, "more columns than rows");
        let staged = &mut self.v[first * n..];
        let Some(most) = peak(staged) else { return false };
        let factor = if first == 0 || most * self.unit > LARGE { rescale(most * self.unit) } else { 1. };
        if factor != 1. || self.unit != 1. {
            self.unit *= factor;
            let unit = self.unit;
            staged.iter_mut().for_each(|x| *x *= unit);
            self.r.iter_mut().for_each(|x| *x *= factor);
            self.inverse.iter_mut().for_each(|x| *x /= factor);
        }
        for top in (0..first - first % GROUP).step_by(GROUP) {
            self.sweep(top, first);
        }
        for j in first..end {
            self.reflector(j);
            if j % GROUP == GROUP - 1 && j + 1 < end {
                self.sweep(j + 1 - GROUP, j + 1);
            }
        }
        true
    }

    fn apply(&self, b: &mut [f64], count: usize) {
        let (v, n, tau) = (&self.v, self.rows, &self.tau);
        for top in (0..count).step_by(GROUP) {
            let within = &self.within[top / GROUP];
            match count - top {
                1 => reflect::<1>(v, n, top, tau, within, b),
                2 => reflect::<2>(v, n, top, tau, within, b),
                3 => reflect::<3>(v, n, top, tau, within, b),
                _ => reflect::<GROUP>(v, n, top, tau, within, b),
            }
        }
    }

    fn invert(&mut self, count: usize) -> bool {
        (inverted(&self.inverse)..count).all(|j| extend_inverse(&mut self.inverse, &self.r[packed(j)..packed(j + 1)]))
    }

    fn regular(&mut self, count: usize, cond: f64) -> bool {
        let square = |values: &[f64]| dots(&[values], values)[0];
        let whole = square(&self.r[..packed(count)]);
        let safe = |inverse: f64| (whole * inverse).sqrt() * cond * MARGIN <= 1.;
        let known = inverted(&self.inverse);
        if 0 < known && known < count {
            self.scratch.clear();
            if !(known..count).all(|j| extend_inverse(&mut self.scratch, &self.r[packed(j) + known..packed(j + 1)])) {
                return false;
            }
            let (leading, trailing) = (square(&self.inverse[..packed(known)]), square(&self.scratch));
            let corner = (known..count).fold(0., |s, j| s + square(&self.r[packed(j)..packed(j) + known]));
            if safe(leading + trailing + leading * corner * trailing) {
                return true;
            }
        }
        self.invert(count) && safe(square(&self.inverse[..packed(count)]))
    }

    pub(crate) fn solve(&mut self, b: &[f64], count: usize, cond: f64) -> Vec<f64> {
        let mut z = b.to_vec();
        self.apply(&mut z, count);
        z.truncate(count);
        if self.unit != 1. {
            z.iter_mut().for_each(|x| *x *= self.unit);
        }
        if self.regular(count, cond) {
            for j in (0..count).rev() {
                let column = &self.r[packed(j)..packed(j + 1)];
                z[j] /= column[j];
                let x = z[j];
                for (target, r) in z[..j].iter_mut().zip(column) {
                    *target -= x * r;
                }
            }
            return z;
        }
        let triangle = Mat::from_fn(count, count, |i, j| if i <= j { self.r[packed(j) + i] } else { 0. });
        lstsq_gelsy(&triangle, &z, Some(cond)).expect("one target per row of the triangle").x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::linalg::qr_r;

    fn sample(rows: usize, cols: usize) -> Mat {
        Mat::from_fn(rows, cols, |i, j| ((i * 37 + j * 101 + 7) as f64 * 0.618_033_988_749).sin() + if i == j { 2. } else { 0. })
    }

    fn all(a: &Mat) -> Cols {
        Cols::select(a, &(0..a.cols()).collect::<Vec<_>>())
    }

    fn factored(a: &Mat) -> Tall {
        let mut out = Tall::new();
        assert!(out.load(&all(a)));
        out
    }

    #[test]
    fn triangle_matches_qr_r() {
        for (rows, cols) in [(40, 1), (40, 7), (50, 13), (9, 9), (30, 30), (64, 21), (7, 6)] {
            let a = sample(rows, cols);
            let tall = factored(&a);
            let expected = qr_r(&a);
            for j in 0..cols {
                for i in 0..=j {
                    assert!((tall.r[packed(j) + i] - expected[(i, j)]).abs() < 1e-12, "{rows}x{cols} r[{i},{j}]");
                }
            }
        }
    }

    #[test]
    fn solutions_match_gelsy_with_and_without_full_rank() {
        let mut a = sample(60, 10);
        let b: Vec<f64> = (0..60).map(|i| (i as f64 * 0.37).cos()).collect();
        let direct = lstsq_gelsy(&a, &b, Some(2e-12)).unwrap().x;
        let mut tall = factored(&a);
        for (x, y) in tall.solve(&b, 10, 2e-12).iter().zip(&direct) {
            assert!((x - y).abs() < 1e-12);
        }
        let leading = lstsq_gelsy(&a.select_cols(&[0, 1, 2, 3]), &b, Some(2e-12)).unwrap().x;
        for (x, y) in tall.solve(&b, 4, 2e-12).iter().zip(&leading) {
            assert!((x - y).abs() < 1e-12);
        }
        for r in 0..60 {
            a[(r, 8)] = a[(r, 0)] - 2. * a[(r, 3)];
            a[(r, 9)] = a[(r, 1)] + a[(r, 2)];
        }
        let deficient = lstsq_gelsy(&a, &b, Some(2e-12)).unwrap();
        assert_eq!(deficient.rank, 8);
        for (x, y) in factored(&a).solve(&b, 10, 2e-12).iter().zip(&deficient.x) {
            assert!((x - y).abs() < 1e-10);
        }
        for r in 0..60 {
            a[(r, 8)] = 0.;
        }
        let dropped = lstsq_gelsy(&a, &b, Some(2e-12)).unwrap();
        for (x, y) in factored(&a).solve(&b, 10, 2e-12).iter().zip(&dropped.x) {
            assert!((x - y).abs() < 1e-10);
        }
        for r in 0..60 {
            a[(r, 8)] = a[(r, 0)] - 2. * a[(r, 3)] + 1e-9 * (r as f64).sin();
            a[(r, 9)] += 1e-9 * (r as f64).cos();
        }
        let strained = lstsq_gelsy(&a, &b, Some(2e-12)).unwrap();
        assert_eq!(strained.rank, 10);
        let ours = factored(&a).solve(&b, 10, 2e-12);
        for (p, q) in a.matvec(&ours).iter().zip(&a.matvec(&strained.x)) {
            assert!((p - q).abs() < 1e-6, "{p} {q}");
        }
    }

    #[test]
    fn appending_continues_the_factorization() {
        let a = sample(45, 11);
        let whole = factored(&a);
        let mut grown = factored(&a.select_cols(&[0, 1, 2, 3, 4]));
        grown.stage_scaled(&all(&a), &[5, 6, 7, 8, 9], &[1.; 45]);
        grown.stage(&a.col(10));
        assert!(grown.commit());
        for (ours, theirs) in grown.r.iter().zip(&whole.r) {
            assert!((ours - theirs).abs() < 1e-13);
        }
        let b: Vec<f64> = (0..45).map(|i| (i as f64 * 0.11).sin()).collect();
        let direct = lstsq_gelsy(&a, &b, Some(2e-12)).unwrap().x;
        for (x, y) in grown.solve(&b, 11, 2e-12).iter().zip(&direct) {
            assert!((x - y).abs() < 1e-12);
        }
        grown.stage(&[f64::NAN; 45]);
        assert!(!grown.commit());
    }

    #[test]
    fn extreme_magnitudes_are_rescaled() {
        let a = sample(40, 6);
        let b: Vec<f64> = (0..40).map(|i| (i as f64 * 0.3).cos()).collect();
        let plain = factored(&a).solve(&b, 6, 2e-12);
        for factor in [1e200, 1e-200] {
            let scaled = Mat::from_fn(40, 6, |i, j| a[(i, j)] * factor);
            for (x, y) in factored(&scaled).solve(&b, 6, 2e-12).iter().zip(&plain) {
                assert!((x * factor - y).abs() < 1e-11 * y.abs().max(1.), "{x} {y}");
            }
            let mut grown = factored(&a.select_cols(&[0, 1, 2, 3]));
            for j in 4..6 {
                grown.stage(&a.col(j).iter().map(|x| x * factor).collect::<Vec<_>>());
            }
            assert!(grown.commit());
            let x = grown.solve(&b, 6, 2e-12);
            let direct = lstsq_gelsy(&Mat::from_fn(40, 6, |i, j| a[(i, j)] * if j >= 4 { factor } else { 1. }), &b, Some(2e-12)).unwrap();
            for (p, q) in x.iter().zip(&direct.x) {
                assert!((p - q).abs() < 1e-9 * q.abs().max(1e-300), "{p} {q} at {factor}");
            }
        }
    }
}
