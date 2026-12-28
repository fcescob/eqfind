use std::cmp::Ordering;

use eqfind_core::Mat;
use eqfind_core::linalg::{gemm_views, norm};
use faer::{Accum, MatMut, MatRef};

use crate::support::column_norm;

const BLOCK: usize = 32;

const CROSSOVER: usize = 128;

#[inline(always)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

const LANES: usize = 16;

fn total(acc: [f64; LANES], tail: f64) -> f64 {
    let mut sums = [0f64; 4];
    for (l, value) in acc.into_iter().enumerate() {
        sums[l % 4] += value;
    }
    (sums[0] + sums[2]) + (sums[1] + sums[3]) + tail
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let ((a, a_rest), (b, b_rest)) = (a[..n].as_chunks::<LANES>(), b[..n].as_chunks::<LANES>());
    let mut acc = [0f64; LANES];
    for (x, y) in a.iter().zip(b) {
        for l in 0..LANES {
            acc[l] = fused(x[l], y[l], acc[l]);
        }
    }
    let tail = a_rest.iter().zip(b_rest).fold(0., |tail, (x, y)| fused(*x, *y, tail));
    total(acc, tail)
}

#[inline]
pub(crate) fn axpy(c: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = fused(c, *xi, *yi);
    }
}

#[inline(always)]
fn update_dots<const N: usize>(columns: [&mut [f64]; N], u: &[f64], c: [f64; N], v: &[f64]) -> [f64; N] {
    let ((u, u_rest), (v, v_rest)) = (u[..v.len()].as_chunks::<LANES>(), v.as_chunks::<LANES>());
    let mut split = columns.map(|x| {
        let (chunks, rest) = x[..v.len() * LANES + v_rest.len()].as_chunks_mut::<LANES>();
        (&mut chunks[..v.len()], rest)
    });
    const HALF: usize = LANES / 2;
    let chunk = |a: [f64; HALF], b: [f64; HALF], c: [f64; HALF]| -> [f64; HALF] { std::array::from_fn(|l| fused(a[l], b[l], c[l])) };
    let halves = |x: &[f64; LANES]| -> [[f64; HALF]; 2] { std::array::from_fn(|h| std::array::from_fn(|l| x[h * HALF + l])) };
    let factors = c.map(|c| [c; HALF]);
    let mut sums = [[[0f64; HALF]; 2]; N];
    for (at, (u, v)) in u.iter().zip(v).enumerate() {
        let (u, v) = (halves(u), halves(v));
        for (((chunks, _), c), sums) in split.iter_mut().zip(factors).zip(&mut sums) {
            let mut x = halves(&chunks[at]);
            for h in 0..2 {
                x[h] = chunk(c, u[h], x[h]);
                sums[h] = chunk(v[h], x[h], sums[h]);
            }
            chunks[at] = std::array::from_fn(|l| x[l / HALF][l % HALF]);
        }
    }
    let acc: [[f64; LANES]; N] = sums.map(|sums| std::array::from_fn(|l| sums[l / HALF][l % HALF]));
    let mut out = [0f64; N];
    for (((out, acc), (_, rest)), c) in out.iter_mut().zip(acc).zip(&mut split).zip(c) {
        let mut tail = 0.;
        for ((x, u), v) in rest.iter_mut().zip(u_rest).zip(v_rest) {
            *x = fused(c, *u, *x);
            tail = fused(*v, *x, tail);
        }
        *out = total(acc, tail);
    }
    out
}

#[inline(always)]
fn measure<const N: usize>(columns: [&mut [f64]; N], previous: &[f64], owed: [f64; N], tail: &[f64]) -> [f64; N] {
    let mut parts = columns.map(|column| column.split_first_mut().expect("step below the row count"));
    let mut along = if let Some((&first, previous)) = previous.split_first() {
        parts.iter_mut().zip(owed).for_each(|((head, _), owed)| **head = fused(owed, first, **head));
        update_dots(parts.each_mut().map(|(_, below)| &mut **below), previous, owed, tail)
    } else {
        parts.each_ref().map(|(_, below)| dot(tail, below))
    };
    along.iter_mut().zip(&parts).for_each(|(along, (head, _))| *along += **head);
    along
}

fn nrm2(v: &[f64]) -> f64 {
    let (blocks, rest) = v.as_chunks::<4>();
    let mut acc = [0f64; 4];
    for x in blocks {
        for l in 0..4 {
            acc[l] = fused(x[l], x[l], acc[l]);
        }
    }
    let lanes: &[usize] = match rest.len() {
        1 => &[3],
        2 => &[2, 3],
        3 => &[0, 1, 3],
        _ => &[],
    };
    for (&l, x) in lanes.iter().zip(rest) {
        acc[l] = fused(*x, *x, acc[l]);
    }
    let sum = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    if sum.is_finite() && sum >= f64::MIN_POSITIVE / f64::EPSILON { sum.sqrt() } else { norm(v) }
}

#[derive(Clone, Debug)]
pub(crate) struct Cols {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Cols {
    pub fn with_capacity(rows: usize, cols: usize) -> Cols {
        Cols { rows, cols: 0, data: Vec::with_capacity(rows * cols) }
    }

    pub fn column(data: Vec<f64>) -> Cols {
        Cols { rows: data.len(), cols: 1, data }
    }

    pub fn push(&mut self, column: impl IntoIterator<Item = f64>) {
        self.data.extend(column);
        self.cols += 1;
        debug_assert_eq!(self.data.len(), self.rows * self.cols);
    }

    #[inline]
    pub fn col(&self, j: usize) -> &[f64] {
        &self.data[j * self.rows..(j + 1) * self.rows]
    }

    pub fn columns(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        self.data.chunks_exact(self.rows.max(1)).take(self.cols)
    }

    pub fn columns_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [f64]> {
        self.data.chunks_exact_mut(self.rows.max(1)).take(self.cols)
    }

    pub fn norms(&self) -> Vec<f64> {
        self.columns().map(column_norm).collect()
    }

    pub fn matvec(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; self.rows];
        for (column, &c) in self.columns().zip(v) {
            axpy(c, column, &mut out);
        }
        out
    }

    pub fn tmatvec(&self, y: &[f64]) -> Vec<f64> {
        self.columns().map(|column| dot(column, y)).collect()
    }

    pub fn remove(&mut self, u: &Cols) {
        debug_assert_eq!(self.rows, u.rows);
        let (rows, width, count) = (self.rows, u.cols, self.cols);
        if rows == 0 || width == 0 || count == 0 {
            return;
        }
        let basis = MatRef::from_column_major_slice(&u.data, rows, width);
        let mut along = vec![0.; width * count];
        gemm_views(
            MatMut::from_column_major_slice_mut(&mut along, width, count),
            Accum::Replace,
            basis.transpose(),
            MatRef::from_column_major_slice(&self.data, rows, count),
            1.,
        );
        gemm_views(
            MatMut::from_column_major_slice_mut(&mut self.data, rows, count),
            Accum::Add,
            basis,
            MatRef::from_column_major_slice(&along, width, count),
            -1.,
        );
    }

    pub fn to_mat(&self) -> Mat {
        let mut out = Mat::zeros(self.rows, self.cols);
        let cols = self.cols;
        let dst = out.as_mut_slice();
        for (j, column) in self.columns().enumerate() {
            for (i, v) in column.iter().enumerate() {
                dst[i * cols + j] = *v;
            }
        }
        out
    }
}

fn lapy2(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let (w, z) = (x.abs().max(y.abs()), x.abs().min(y.abs()));
    if z == 0. || w > f64::MAX { w } else { w * (1. + (z / w) * (z / w)).sqrt() }
}

fn larfg(alpha: &mut f64, x: &mut [f64]) -> f64 {
    if x.is_empty() {
        return 0.;
    }
    let mut xnorm = nrm2(x);
    if xnorm == 0. {
        return 0.;
    }
    let mut beta = -lapy2(*alpha, xnorm).copysign(*alpha);
    let safmin = f64::MIN_POSITIVE / (f64::EPSILON * 0.5);
    let mut rescaled = 0;
    if beta.abs() < safmin {
        let grow = 1. / safmin;
        loop {
            rescaled += 1;
            x.iter_mut().for_each(|v| *v *= grow);
            beta *= grow;
            *alpha *= grow;
            if !(beta.abs() < safmin && rescaled < 20) {
                break;
            }
        }
        xnorm = nrm2(x);
        beta = -lapy2(*alpha, xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let scale = 1. / (*alpha - beta);
    x.iter_mut().for_each(|v| *v *= scale);
    for _ in 0..rescaled {
        beta *= safmin;
    }
    *alpha = beta;
    tau
}

fn iamax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate().skip(1) {
        if x.abs() > v[best].abs() {
            best = i;
        }
    }
    best
}

pub(crate) struct Factor {
    rows: usize,
    cols: usize,
    a: Vec<f64>,
    tau: Vec<f64>,
    perm: Vec<usize>,
}

impl Factor {
    pub fn new(matrix: Cols, floor: f64) -> Factor {
        let Cols { rows, cols, data: mut a } = matrix;
        let steps = rows.min(cols);
        let mut tau = Vec::with_capacity(steps);
        let mut perm: Vec<usize> = (0..cols).collect();
        let mut partial: Vec<f64> = a.chunks_exact(rows.max(1)).take(cols).map(nrm2).collect();
        let mut exact = partial.clone();
        let mut owed = vec![0.; cols];
        let mut due = vec![0.; cols];
        let tolerance = (f64::EPSILON * 0.5).sqrt();
        let blocked = steps.saturating_sub(CROSSOVER);
        for i in 0..steps {
            let pivot = i + iamax(&partial[i..]);
            if pivot != i {
                let (head, tail) = a.split_at_mut(pivot * rows);
                head[i * rows..(i + 1) * rows].swap_with_slice(&mut tail[..rows]);
                perm.swap(i, pivot);
                owed.swap(i, pivot);
                partial[pivot] = partial[i];
                exact[pivot] = exact[i];
            }
            let (head, rest) = a.split_at_mut((i + 1) * rows);
            let (before, column) = head.split_at_mut(i * rows);
            let previous: &[f64] = if i > 0 { &before[(i - 1) * rows + i..] } else { &[] };
            let column = &mut column[i..];
            if i > 0 {
                axpy(owed[i], previous, column);
            }
            let (alpha, tail) = column.split_first_mut().expect("step below the row count");
            let scalar = larfg(alpha, tail);
            let above = alpha.abs() > floor;
            if !above {
                break;
            }
            tau.push(scalar);
            let tail: &[f64] = tail;
            due.copy_from_slice(&owed);
            let mut settle = |j: usize, column: &mut [f64], along: f64| {
                let (head, below) = column[i..].split_first_mut().expect("step below the row count");
                let step = if scalar == 0. { 0. } else { -scalar * along };
                *head += step;
                owed[j] = step;
                if partial[j] != 0. {
                    let ratio = head.abs() / partial[j];
                    let kept = if i < blocked { ((1. + ratio) * (1. - ratio)).max(0.) } else { (1. - ratio * ratio).max(0.) };
                    let since = partial[j] / exact[j];
                    if kept * (since * since) <= tolerance {
                        if i + 1 < rows {
                            axpy(step, tail, below);
                            owed[j] = 0.;
                            partial[j] = nrm2(below);
                            exact[j] = partial[j];
                        } else {
                            partial[j] = 0.;
                            exact[j] = 0.;
                        }
                    } else {
                        partial[j] *= kept.sqrt();
                    }
                }
            };
            let mut j = i + 1;
            let mut pairs = rest.chunks_exact_mut(2 * rows);
            for pair in &mut pairs {
                let (a, b) = pair.split_at_mut(rows);
                let along = measure([&mut a[i..], &mut b[i..]], previous, [due[j], due[j + 1]], tail);
                settle(j, a, along[0]);
                settle(j + 1, b, along[1]);
                j += 2;
            }
            for column in pairs.into_remainder().chunks_exact_mut(rows) {
                let [along] = measure([&mut column[i..]], previous, [due[j]], tail);
                settle(j, column, along);
            }
        }
        Factor { rows, cols, a, tau, perm }
    }

    pub fn steps(&self) -> usize {
        self.tau.len()
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    #[inline]
    pub fn r(&self, i: usize, j: usize) -> f64 {
        debug_assert!(i <= j && i < self.steps());
        self.a[j * self.rows + i]
    }

    pub fn rank(&self, threshold: f64) -> usize {
        (0..self.steps()).filter(|&i| self.r(i, i).abs() > threshold).count()
    }

    pub fn solve_upper(&self, rank: usize, b: &[f64]) -> Vec<f64> {
        let mut x = b[..rank].to_vec();
        for i in (0..rank).rev() {
            let value = (i + 1..rank).rev().fold(x[i], |value, j| value - self.r(i, j) * x[j]);
            x[i] = value / self.r(i, i);
        }
        x
    }

    pub fn q(&self) -> Cols {
        let (rows, steps) = (self.rows, self.steps());
        let mut q = Cols { rows, cols: steps, data: vec![0.; rows * steps] };
        for j in 0..steps {
            q.data[j * rows + j] = 1.;
        }
        let mut v: Vec<f64> = Vec::new();
        let mut t = [0f64; BLOCK * BLOCK];
        let mut work: Vec<f64> = Vec::new();
        for start in (0..steps).step_by(BLOCK).rev() {
            let size = BLOCK.min(steps - start);
            let (height, count) = (rows - start, steps - start);
            v.clear();
            for p in 0..size {
                let column = &self.a[(start + p) * rows + start..(start + p + 1) * rows];
                v.extend(column.iter().enumerate().map(|(i, value)| match i.cmp(&p) {
                    Ordering::Less => 0.,
                    Ordering::Equal => 1.,
                    Ordering::Greater => *value,
                }));
            }
            for p in 0..size {
                let scalar = self.tau[start + p];
                let (earlier, column) = t[..(p + 1) * BLOCK].split_at_mut(p * BLOCK);
                for k in 0..p {
                    column[k] = -scalar * dot(&v[k * height + p..(k + 1) * height], &v[p * height + p..(p + 1) * height]);
                }
                for k in 0..p {
                    column[k] = (k..p).map(|s| earlier[s * BLOCK + k] * column[s]).sum();
                }
                column[p] = scalar;
            }
            let reflectors = MatRef::from_column_major_slice(&v, height, size);
            let mut target = MatMut::from_column_major_slice_mut(&mut q.data[start * rows..], rows, count).subrows_mut(start, height);
            work.clear();
            work.resize(size * count, 0.);
            gemm_views(MatMut::from_column_major_slice_mut(&mut work, size, count), Accum::Replace, reflectors.transpose(), target.as_ref(), 1.);
            for column in work.chunks_exact_mut(size) {
                for k in 0..size {
                    column[k] = (k..size).map(|p| t[p * BLOCK + k] * column[p]).sum();
                }
            }
            gemm_views(target.as_mut(), Accum::Add, reflectors, MatRef::from_column_major_slice(&work, size, count), -1.);
        }
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn normal(rows: usize, cols: usize, seed: u64) -> Cols {
        Cols { rows, cols, data: Generator::new(seed).standard_normal_vec(rows * cols) }
    }

    fn unit(mut m: Cols) -> Cols {
        let norms = m.norms();
        for (column, size) in m.columns_mut().zip(norms) {
            column.iter_mut().for_each(|v| *v /= size);
        }
        m
    }

    #[test]
    fn norm_matches_expected_rounding() {
        let z = Generator::new(2024).standard_normal_vec(64);
        #[rustfmt::skip]
        let expected: [(usize, u64); 14] = [
            (1, 0x3ff07632a01e361c), (2, 0x3fff00928fd46cc1), (3, 0x4002032536cd965f), (4, 0x40039f71d4d9f571),
            (5, 0x400690ce77437131), (6, 0x400692720b06e887), (7, 0x400799b6764b3006), (9, 0x400bfcd9283f9085),
            (10, 0x400ca00143ba1428), (11, 0x400d14374f5f89a9), (12, 0x400da9645f7cea63), (37, 0x401675d7fa47f436),
            (63, 0x401da0cf7e28a907), (64, 0x401dbfecce458f62),
        ];
        for (n, bits) in expected {
            assert_eq!(nrm2(&z[..n]).to_bits(), bits, "{n} entries");
        }
        assert!((nrm2(&[3e200, 4e200]) / 5e200 - 1.).abs() < 1e-15);
        assert!((nrm2(&[3e-200, 4e-200]) / 5e-200 - 1.).abs() < 1e-15);
        assert_eq!(nrm2(&[]), 0.);
    }

    #[test]
    fn unit_columns_are_pivoted_in_expected_order() {
        #[rustfmt::skip]
        let cases: [(u64, usize, usize, &[usize]); 7] = [
            (1, 12, 6, &[2, 5, 1, 0, 4, 3]),
            (2, 20, 20, &[0, 13, 12, 11, 4, 16, 1, 15, 2, 3, 8, 19, 17, 5, 6, 10, 14, 7, 18, 9]),
            (3, 37, 15, &[1, 4, 10, 2, 8, 9, 11, 13, 14, 12, 6, 7, 3, 0, 5]),
            (4, 48, 30, &[23, 24, 5, 10, 13, 27, 29, 16, 20, 18, 25, 28, 15, 4, 21, 26, 8, 2, 12, 14, 7, 3, 19, 11, 22, 0, 9, 17, 1, 6]),
            (5, 9, 14, &[0, 12, 5, 9, 7, 6, 11, 3, 13, 4, 10, 2, 1, 8]),
            (6, 60, 40, &[3, 32, 25, 33, 14, 17, 18, 27, 20, 39, 10, 5, 6, 34, 30, 36, 1, 8, 7, 37, 21, 23, 35, 31, 0, 12, 29, 9, 16, 28, 22, 38, 19, 11, 15, 26, 4, 24, 2, 13]),
            (7, 150, 60, &[0, 38, 29, 16, 9, 34, 1, 22, 56, 52, 24, 30, 15, 35, 48, 51, 6, 4, 45, 41, 50, 33, 31, 32, 28, 55, 46, 58, 13, 12, 53, 25, 27, 43, 44, 23, 8, 19, 42, 11, 5, 2, 20, 17, 37, 3, 36, 18, 57, 14, 40, 47, 26, 7, 54, 59, 39, 21, 10, 49]),
        ];
        for (seed, rows, cols, expected) in cases {
            let factor = Factor::new(unit(normal(rows, cols, seed)), -1.);
            assert_eq!(factor.perm(), expected, "seed {seed}");
        }
    }

    #[test]
    fn factors_reproduce_the_matrix_and_stop_at_the_floor() {
        let (rows, cols) = (70, 50);
        let mut m = normal(rows, cols, 7);
        for j in cols / 2..cols {
            let (head, tail) = m.data.split_at_mut(j * rows);
            let source = &head[(j - cols / 2) * rows..(j - cols / 2 + 1) * rows];
            tail[..rows].iter_mut().zip(source).for_each(|(t, s)| *t = s + 1e-9 * *t);
        }
        let full = Factor::new(m.clone(), -1.);
        assert_eq!(full.steps(), cols);
        let q = full.q();
        for (i, a) in q.columns().enumerate() {
            for (j, b) in q.columns().enumerate() {
                assert!((dot(a, b) - if i == j { 1. } else { 0. }).abs() < 1e-13, "Q^T Q at ({i},{j})");
            }
        }
        for (j, &p) in full.perm().iter().enumerate() {
            let coefficients: Vec<f64> = (0..cols).map(|i| if i <= j { full.r(i, j) } else { 0. }).collect();
            let rebuilt = q.matvec(&coefficients);
            assert!(rebuilt.iter().zip(m.col(p)).all(|(a, b)| (a - b).abs() < 1e-12), "column {p}");
        }
        let floor = 1e-6;
        let rank = full.rank(floor);
        assert_eq!(rank, cols / 2);
        let short = Factor::new(m, floor);
        assert_eq!(short.steps(), rank);
        assert_eq!(&short.perm()[..rank], &full.perm()[..rank]);
        for i in 0..rank {
            for j in i..cols {
                let column = short.perm()[j];
                let at = full.perm().iter().position(|&p| p == column).unwrap();
                assert_eq!(short.r(i, j).to_bits(), full.r(i, at).to_bits(), "R[{i},{j}]");
            }
        }
        let leading = short.q();
        assert_eq!(leading.cols, rank);
        assert!(leading.data.iter().zip(&q.data[..rank * rows]).all(|(a, b)| (a - b).abs() < 1e-13));
    }

    #[test]
    fn removing_a_span_leaves_the_orthogonal_part() {
        let (rows, cols) = (40, 9);
        let u = Factor::new(normal(rows, cols, 3), -1.).q();
        let mut x = normal(rows, 4, 5);
        let original = x.clone();
        x.remove(&u);
        for (left, start) in x.columns().zip(original.columns()) {
            assert!(u.tmatvec(left).iter().all(|c| c.abs() < 1e-14));
            let along = u.matvec(&u.tmatvec(start));
            assert!(left.iter().zip(start).zip(&along).all(|((l, s), a)| (l + a - s).abs() < 1e-14));
        }
    }
}
