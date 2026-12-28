use eqfind_core::Mat;
use eqfind_core::linalg::{gemm_views, gram_lower, pairwise_sum};
use faer::linalg::matmul::triangular::{BlockStructure, matmul as gemm_triangular};
use faer::{Accum, MatMut, MatRef, Par};

pub(crate) fn max_nan(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        best = best.max(v);
    }
    best
}

pub(crate) fn min_nan(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut best = f64::INFINITY;
    for v in values {
        if v.is_nan() {
            return f64::NAN;
        }
        best = best.min(v);
    }
    best
}

fn sum_products(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    if a.len() < 8 {
        let mut it = a.iter().zip(b).map(|(x, y)| x * y);
        let first = it.next().unwrap_or(0.);
        return it.fold(first, |s, v| s + v);
    }
    let products: Vec<f64> = a.iter().zip(b).map(|(x, y)| x * y).collect();
    pairwise_sum(&products)
}

pub(crate) fn norm_last(row: &[f64]) -> f64 {
    sum_products(row, row).sqrt()
}

pub(crate) fn column_means(a: &Mat) -> Vec<f64> {
    let mut out = vec![0.; a.cols()];
    for row in a.row_iter() {
        for (o, v) in out.iter_mut().zip(row) {
            *o += v;
        }
    }
    let n = a.rows() as f64;
    out.iter_mut().for_each(|v| *v /= n);
    out
}

pub(crate) fn column_stds(a: &Mat, means: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; a.cols()];
    for row in a.row_iter() {
        for ((o, v), m) in out.iter_mut().zip(row).zip(means) {
            let c = v - m;
            *o += c * c;
        }
    }
    let n = a.rows() as f64;
    out.iter_mut().for_each(|v| *v = (*v / n).sqrt());
    out
}

pub(crate) fn column_ranges(a: &Mat) -> Vec<f64> {
    (0..a.cols()).map(|j| eqfind_core::linalg::ptp(&a.col(j))).collect()
}

pub(crate) fn tail_columns(a: &Mat, from: usize) -> Mat {
    Mat::from_fn(a.rows(), a.cols() - from, |i, j| a[(i, from + j)])
}

pub(crate) fn head_columns(a: &Mat, to: usize) -> Mat {
    Mat::from_fn(a.rows(), to, |i, j| a[(i, j)])
}

#[inline(always)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline]
fn dot_wide(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    const LANES: usize = 16;
    let (a_wide, a_rest) = a.as_chunks::<LANES>();
    let (b_wide, b_rest) = b.as_chunks::<LANES>();
    let mut acc = [0f64; LANES];
    for (x, y) in a_wide.iter().zip(b_wide) {
        for k in 0..LANES {
            acc[k] = fused(x[k], y[k], acc[k]);
        }
    }
    let mut width = LANES;
    while width > 1 {
        width /= 2;
        for k in 0..width {
            acc[k] += acc[k + width];
        }
    }
    a_rest.iter().zip(b_rest).fold(acc[0], |sum, (x, y)| fused(*x, *y, sum))
}

#[inline]
fn add_scaled(s: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = fused(s, *xi, *yi);
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Reflectors {
    n: usize,
    p: usize,
    a: Vec<f64>,
    tau: Vec<f64>,
    v: Vec<f64>,
    inner: Vec<f64>,
    coupled: Vec<f64>,
}

impl Reflectors {
    pub(crate) fn factor(&mut self, m: &Mat) {
        let (n, p) = m.shape();
        debug_assert!(n >= p);
        (self.n, self.p) = (n, p);
        self.a.resize(n * p, 0.);
        self.tau.resize(p, 0.);
        for (i, row) in m.row_iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                self.a[j * n + i] = *v;
            }
        }
        for k in 0..p {
            let (head, rest) = self.a.split_at_mut((k + 1) * n);
            let (alpha, tail) = head[k * n + k..].split_first_mut().expect("a diagonal entry");
            let below = dot_wide(tail, tail).sqrt();
            if below == 0. {
                self.tau[k] = 0.;
                continue;
            }
            let beta = if *alpha >= 0. { -alpha.hypot(below) } else { alpha.hypot(below) };
            let tau = (beta - *alpha) / beta;
            let scale = 1. / (*alpha - beta);
            tail.iter_mut().for_each(|v| *v *= scale);
            *alpha = beta;
            self.tau[k] = tau;
            for column in rest.chunks_exact_mut(n) {
                let (first, others) = column[k..].split_first_mut().expect("a diagonal entry");
                let s = -tau * (*first + dot_wide(tail, others));
                *first += s;
                add_scaled(s, tail, others);
            }
        }
    }

    pub(crate) fn weakest_pivot(&self) -> f64 {
        min_nan((0..self.p).map(|k| self.a[k * self.n + k].abs()))
    }

    pub(crate) fn rotate(&self, b: &mut [f64]) {
        debug_assert_eq!(b.len(), self.n);
        for k in 0..self.p {
            if self.tau[k] == 0. {
                continue;
            }
            let tail = &self.a[k * self.n + k + 1..(k + 1) * self.n];
            let (first, others) = b[k..].split_first_mut().expect("a diagonal entry");
            let s = -self.tau[k] * (*first + dot_wide(tail, others));
            *first += s;
            add_scaled(s, tail, others);
        }
    }

    pub(crate) fn solve(&self, top: &[f64]) -> Vec<f64> {
        let (n, p) = (self.n, self.p);
        let mut x = top[..p].to_vec();
        for j in (0..p).rev() {
            let column = &self.a[j * n..j * n + j + 1];
            x[j] /= column[j];
            let pivot = x[j];
            for (xi, r) in x[..j].iter_mut().zip(column) {
                *xi -= r * pivot;
            }
        }
        x
    }

    pub(crate) fn complement(&mut self, b: &Mat, out: &mut Mat) {
        let (n, p, c) = (self.n, self.p, b.cols());
        debug_assert!(b.rows() == n && out.shape() == (n - p, c));
        self.v.resize(n * p, 0.);
        for i in 0..n {
            let row = &mut self.v[i * p..(i + 1) * p];
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = match i.cmp(&k) {
                    std::cmp::Ordering::Less => 0.,
                    std::cmp::Ordering::Equal => 1.,
                    std::cmp::Ordering::Greater => self.a[k * n + i],
                };
            }
        }
        self.inner.resize(p * p, 0.);
        self.coupled.resize(p * c, 0.);
        let v = MatRef::from_row_major_slice(&self.v, n, p);
        gemm_triangular(
            MatMut::from_row_major_slice_mut(&mut self.inner, p, p),
            BlockStructure::StrictTriangularLower,
            Accum::Replace,
            v.transpose(),
            BlockStructure::Rectangular,
            v,
            BlockStructure::Rectangular,
            1.,
            Par::Seq,
        );
        gemm_views(
            MatMut::from_row_major_slice_mut(&mut self.coupled, p, c),
            Accum::Replace,
            v.transpose(),
            MatRef::from_row_major_slice(b.as_slice(), n, c),
            1.,
        );
        for i in 0..p {
            let (done, rest) = self.coupled.split_at_mut(i * c);
            let row = &mut rest[..c];
            for (j, earlier) in done.chunks_exact(c).enumerate() {
                add_scaled(-self.inner[i * p + j], earlier, row);
            }
            let tau = self.tau[i];
            row.iter_mut().for_each(|x| *x *= tau);
        }
        out.as_mut_slice().copy_from_slice(&b.as_slice()[p * c..]);
        gemm_views(
            MatMut::from_row_major_slice_mut(out.as_mut_slice(), n - p, c),
            Accum::Add,
            MatRef::from_row_major_slice(&self.v[p * p..], n - p, p),
            MatRef::from_row_major_slice(&self.coupled, p, c),
            -1.,
        );
    }
}

pub(crate) fn product_into(a: &Mat, b: &Mat, out: &mut Mat, at: usize) {
    let (n, k, w) = (a.rows(), a.cols(), b.cols());
    debug_assert!(b.rows() == k && out.rows() == n && at + w <= out.cols());
    let width = out.cols();
    let target = MatMut::from_row_major_slice_mut(out.as_mut_slice(), n, width);
    gemm_views(
        target.subcols_mut(at, w),
        Accum::Replace,
        MatRef::from_row_major_slice(a.as_slice(), n, k),
        MatRef::from_row_major_slice(b.as_slice(), k, w),
        1.,
    );
}

pub(crate) fn gram(b: &Mat, out: &mut Mat) {
    let (n, c) = b.shape();
    debug_assert_eq!(out.shape(), (c, c));
    gram_lower(MatMut::from_row_major_slice_mut(out.as_mut_slice(), c, c), MatRef::from_row_major_slice(b.as_slice(), n, c));
    for i in 0..c {
        for j in 0..i {
            out[(j, i)] = out[(i, j)];
        }
    }
}
