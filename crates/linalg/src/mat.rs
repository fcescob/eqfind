use crate::buffer;
use faer::linalg::matmul::matmul as gemm;
use faer::linalg::matmul::triangular::{self, BlockStructure};
use faer::{Accum, MatMut, MatRef, Par};
use std::ops::{Index, IndexMut};

const GEMM_MIN_WORK: usize = 32;
const GRAM_TRIANGULAR_MIN: usize = 48;
const F32_GEMM_MIN_WORK: usize = 64;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_PRODUCT_MIN_WORK: usize = 12_000;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_PRODUCT_MIN_SECTION: usize = 100;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_GRAM_MIN_ORDER: usize = 8;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_GRAM_MIN_WORK: usize = 8192;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_F32_MIN_WORK: usize = 20_000;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_MATVEC_MIN_ENTRIES: usize = 8192;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_TMATVEC_MIN_ENTRIES: usize = 4096;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_DOT_MIN_LEN: usize = 2048;

pub fn gemm_views(mut dst: MatMut<'_, f64>, accum: Accum, lhs: MatRef<'_, f64>, rhs: MatRef<'_, f64>, alpha: f64) {
    system_blas! {
        if system_product(dst.nrows(), dst.ncols(), lhs.ncols()) {
            let beta = if matches!(accum, Accum::Add) { 1. } else { 0. };
            if crate::accelerate::dgemm_views(dst.as_mut(), lhs, rhs, alpha, beta) {
                return;
            }
        }
    }
    gemm(dst.as_mut(), accum, lhs, rhs, alpha, Par::Seq);
}

pub fn gram_lower(mut dst: MatMut<'_, f64>, b: MatRef<'_, f64>) {
    system_blas! {
        if system_gram(b.nrows(), b.ncols()) && crate::accelerate::dsyrk_views(dst.as_mut(), b) {
            return;
        }
    }
    let whole = BlockStructure::Rectangular;
    triangular::matmul(dst.as_mut(), BlockStructure::TriangularLower, Accum::Replace, b.transpose(), whole, b, whole, 1., Par::Seq);
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_product(m: usize, n: usize, k: usize) -> bool {
    let work = m * n * k;
    work >= SYSTEM_PRODUCT_MIN_WORK && work / m.max(n).max(k) >= SYSTEM_PRODUCT_MIN_SECTION && crate::backend::system()
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_gram(m: usize, n: usize) -> bool {
    n >= SYSTEM_GRAM_MIN_ORDER && m * n * n >= SYSTEM_GRAM_MIN_WORK && crate::backend::system()
}

fn product_into(transpose_a: bool, m: usize, n: usize, k: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    system_blas! {
        if system_product(m, n, k) {
            return crate::accelerate::dgemm(transpose_a, m, n, k, a, b, out);
        }
    }
    let dst = MatMut::from_column_major_slice_mut(out, n, m);
    let b_t = MatRef::from_column_major_slice(b, n, k);
    if transpose_a {
        gemm(dst, Accum::Replace, b_t, MatRef::from_column_major_slice(a, m, k).transpose(), 1., Par::Seq);
    } else {
        gemm(dst, Accum::Replace, b_t, MatRef::from_column_major_slice(a, k, m), 1., Par::Seq);
    }
}

fn gram_upper_into(m: usize, n: usize, a: &[f64], out: &mut [f64]) {
    system_blas! {
        if system_gram(m, n) {
            return crate::accelerate::dsyrk_upper(m, n, a, out);
        }
    }
    let at = MatRef::from_column_major_slice(a, n, m);
    let dst = MatMut::from_column_major_slice_mut(out, n, n);
    if n >= GRAM_TRIANGULAR_MIN {
        triangular::matmul(
            dst,
            BlockStructure::TriangularLower,
            Accum::Replace,
            at,
            BlockStructure::Rectangular,
            at.transpose(),
            BlockStructure::Rectangular,
            1.,
            Par::Seq,
        );
    } else {
        gemm(dst, Accum::Replace, at, at.transpose(), 1., Par::Seq);
    }
}

pub fn matmul_f32(a: &[f32], rows: usize, inner: usize, b: &[f32], cols: usize) -> Vec<f32> {
    assert_eq!(a.len(), rows * inner, "left operand is not {rows}x{inner}");
    assert_eq!(b.len(), inner * cols, "right operand is not {inner}x{cols}");
    let mut out = vec![0f32; rows * cols];
    let work = rows * inner * cols;
    if work == 0 {
        return out;
    }
    system_blas! {
        if work >= SYSTEM_F32_MIN_WORK && crate::backend::system() {
            crate::accelerate::sgemm(rows, cols, inner, a, b, &mut out);
            return out;
        }
    }
    if work >= F32_GEMM_MIN_WORK {
        gemm(
            MatMut::from_column_major_slice_mut(&mut out, cols, rows),
            Accum::Replace,
            MatRef::from_column_major_slice(b, cols, inner),
            MatRef::from_column_major_slice(a, inner, rows),
            1f32,
            Par::Seq,
        );
    } else {
        for (a_row, dst) in a.chunks_exact(inner).zip(out.chunks_exact_mut(cols)) {
            for (&x, b_row) in a_row.iter().zip(b.chunks_exact(cols)) {
                for (d, &y) in dst.iter_mut().zip(b_row) {
                    *d += x * y;
                }
            }
        }
    }
    out
}

pub fn matmul_add_f32(a: &[f32], a_step: usize, b: &[f32], c: &mut [f32], c_step: usize, rows: usize, inner: usize) {
    if rows == 0 || inner == 0 || b.is_empty() {
        return;
    }
    let cols = b.len() / inner;
    assert_eq!(b.len(), cols * inner, "right operand does not hold {inner} rows");
    assert!(a_step >= inner && a.len() >= (rows - 1) * a_step + inner, "left operand does not hold {rows} rows of {inner}, {a_step} apart");
    assert!(c_step >= cols && c.len() >= (rows - 1) * c_step + cols, "result does not hold {rows} rows of {cols}, {c_step} apart");
    system_blas! {
        if crate::backend::system() {
            return crate::accelerate::sgemm_add(rows, inner, a, a_step, b, c, c_step);
        }
    }
    for r in 0..rows {
        let out = &mut c[r * c_step..r * c_step + cols];
        for (&x, b) in a[r * a_step..r * a_step + inner].iter().zip(b.chunks_exact(cols)) {
            for (out, &b) in out.iter_mut().zip(b) {
                *out += x * b;
            }
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Clone for Mat {
    fn clone(&self) -> Self {
        let mut data = buffer::storage(self.data.len());
        data.extend_from_slice(&self.data);
        Self { rows: self.rows, cols: self.cols, data }
    }
}

impl Drop for Mat {
    fn drop(&mut self) {
        buffer::retire(std::mem::take(&mut self.data));
    }
}

impl Mat {
    fn unset(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: buffer::overwritten(rows * cols) }
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: buffer::zeros(rows * cols) }
    }

    pub fn filled(rows: usize, cols: usize, value: f64) -> Self {
        Self { rows, cols, data: vec![value; rows * cols] }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.;
        }
        m
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols, "storage does not match {rows}x{cols}");
        Self { rows, cols, data }
    }

    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut data = buffer::storage(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }
        Self { rows, cols, data }
    }

    pub fn from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Self {
        let cols = rows.first().map_or(0, |r| r.as_ref().len());
        let mut data = buffer::storage(rows.len() * cols);
        for r in rows {
            assert_eq!(r.as_ref().len(), cols, "ragged rows");
            data.extend_from_slice(r.as_ref());
        }
        Self { rows: rows.len(), cols, data }
    }

    pub fn from_cols<C: AsRef<[f64]>>(cols: &[C]) -> Self {
        let rows = cols.first().map_or(0, |c| c.as_ref().len());
        let mut m = Self::zeros(rows, cols.len());
        for (j, c) in cols.iter().enumerate() {
            let c = c.as_ref();
            assert_eq!(c.len(), rows, "ragged columns");
            for i in 0..rows {
                m.data[i * cols.len() + j] = c[i];
            }
        }
        m
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn into_vec(mut self) -> Vec<f64> {
        std::mem::take(&mut self.data)
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }

    pub fn row_iter(&self) -> impl ExactSizeIterator<Item = &[f64]> + '_ {
        let cols = self.cols;
        (0..self.rows).map(move |i| &self.data[i * cols..(i + 1) * cols])
    }

    pub fn col(&self, j: usize) -> Vec<f64> {
        assert!(j < self.cols);
        (0..self.rows).map(|i| self.data[i * self.cols + j]).collect()
    }

    pub fn col_iter(&self, j: usize) -> impl ExactSizeIterator<Item = f64> + '_ {
        assert!(j < self.cols);
        (0..self.rows).map(move |i| self.data[i * self.cols + j])
    }

    pub fn set_col(&mut self, j: usize, values: &[f64]) {
        assert!(j < self.cols && values.len() == self.rows);
        for (i, v) in values.iter().enumerate() {
            self.data[i * self.cols + j] = *v;
        }
    }

    pub fn columns(&self) -> Vec<Vec<f64>> {
        (0..self.cols).map(|j| self.col(j)).collect()
    }

    pub fn t(&self) -> Self {
        let mut out = Self::unset(self.cols, self.rows);
        crate::kernels::transpose_into(&self.data, self.rows, self.cols, &mut out.data);
        out
    }

    pub fn select_rows(&self, indices: &[usize]) -> Self {
        let mut data = buffer::storage(indices.len() * self.cols);
        for &i in indices {
            data.extend_from_slice(self.row(i));
        }
        Self { rows: indices.len(), cols: self.cols, data }
    }

    pub fn select_cols(&self, indices: &[usize]) -> Self {
        let mut data = buffer::storage(self.rows * indices.len());
        for i in 0..self.rows {
            let row = self.row(i);
            data.extend(indices.iter().map(|&j| row[j]));
        }
        Self { rows: self.rows, cols: indices.len(), data }
    }

    pub fn slice_rows(&self, start: usize, end: usize) -> Self {
        assert!(start <= end && end <= self.rows);
        let mut data = buffer::storage((end - start) * self.cols);
        data.extend_from_slice(&self.data[start * self.cols..end * self.cols]);
        Self { rows: end - start, cols: self.cols, data }
    }

    pub fn hstack(parts: &[&Mat]) -> Self {
        let rows = parts.first().map_or(0, |p| p.rows);
        let cols = parts.iter().map(|p| p.cols).sum();
        let mut data = buffer::storage(rows * cols);
        for i in 0..rows {
            for p in parts {
                assert_eq!(p.rows, rows, "hstack needs equal row counts");
                data.extend_from_slice(p.row(i));
            }
        }
        Self { rows, cols, data }
    }

    pub fn vstack(parts: &[&Mat]) -> Self {
        let cols = parts.first().map_or(0, |p| p.cols);
        let mut data = buffer::storage(parts.iter().map(|p| p.data.len()).sum());
        for p in parts {
            assert_eq!(p.cols, cols, "vstack needs equal column counts");
            data.extend_from_slice(&p.data);
        }
        Self { rows: data.len().checked_div(cols).unwrap_or(0), cols, data }
    }

    pub fn matmul(&self, other: &Mat) -> Mat {
        assert_eq!(self.cols, other.rows, "matmul shape mismatch");
        let (m, k, n) = (self.rows, self.cols, other.cols);
        if m * k * n >= GEMM_MIN_WORK {
            let mut out = Mat::unset(m, n);
            product_into(false, m, n, k, &self.data, &other.data, &mut out.data);
            if out.is_finite() {
                return out;
            }
        }
        let mut out = Mat::zeros(m, n);
        for (a, dst) in self.row_iter().zip(out.data.chunks_exact_mut(n.max(1))) {
            for (&aik, b) in a.iter().zip(other.row_iter()) {
                if aik != 0. {
                    axpy(aik, b, dst);
                }
            }
        }
        out
    }

    pub fn t_matmul(&self, other: &Mat) -> Mat {
        assert_eq!(self.rows, other.rows, "t_matmul shape mismatch");
        let (m, p, n) = (self.rows, self.cols, other.cols);
        if m * p * n >= GEMM_MIN_WORK {
            let mut out = Mat::unset(p, n);
            product_into(true, p, n, m, &self.data, &other.data, &mut out.data);
            if out.is_finite() {
                return out;
            }
        }
        let mut out = Mat::zeros(p, n);
        if n > 0 {
            for (a, b) in self.row_iter().zip(other.row_iter()) {
                for (&aik, dst) in a.iter().zip(out.data.chunks_exact_mut(n)) {
                    if aik != 0. {
                        axpy(aik, b, dst);
                    }
                }
            }
        }
        out
    }

    pub fn gram(&self) -> Mat {
        let (m, n) = (self.rows, self.cols);
        let mut out = Mat::zeros(n, n);
        let mut done = false;
        if m * n * n >= GEMM_MIN_WORK {
            gram_upper_into(m, n, &self.data, &mut out.data);
            done = out.is_finite();
            if done {
                for i in 1..n {
                    for j in 0..i {
                        out.data[i * n + j] = out.data[j * n + i];
                    }
                }
            } else {
                out.data.fill(0.);
            }
        }
        if !done {
            for r in self.row_iter() {
                for (i, &ri) in r.iter().enumerate() {
                    if ri != 0. {
                        axpy(ri, &r[..=i], &mut out.data[i * n..i * n + i + 1]);
                    }
                }
            }
            for i in 1..n {
                for j in 0..i {
                    out.data[j * n + i] = out.data[i * n + j];
                }
            }
        }
        out
    }

    pub fn matvec(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(self.cols, v.len(), "matvec shape mismatch");
        system_blas! {
            let (m, n) = (self.rows, self.cols);
            if m * n >= SYSTEM_MATVEC_MIN_ENTRIES && m >= 8 && n >= 32 && crate::backend::system() {
                let mut out = vec![0.; m];
                crate::accelerate::dgemv(false, m, n, &self.data, v, &mut out);
                return out;
            }
        }
        self.row_iter().map(|r| dot(r, v)).collect()
    }

    pub fn tmatvec(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(self.rows, v.len(), "tmatvec shape mismatch");
        let n = self.cols;
        let mut out = vec![0.; n];
        if n == 0 {
            return out;
        }
        system_blas! {
            let m = self.rows;
            if m * n >= SYSTEM_TMATVEC_MIN_ENTRIES && m >= 32 && n >= 8 && crate::backend::system() {
                crate::accelerate::dgemv(true, m, n, &self.data, v, &mut out);
                if all_finite(&out) {
                    return out;
                }
                out.fill(0.);
            }
        }
        let mut rows = self.data.chunks_exact(4 * n);
        let (weights, last_weights) = v.as_chunks::<4>();
        for (block, w) in (&mut rows).zip(weights) {
            if w.iter().all(|&x| x != 0.) {
                let (r0, rest) = block.split_at(n);
                let (r1, rest) = rest.split_at(n);
                let (r2, r3) = rest.split_at(n);
                for (j, o) in out.iter_mut().enumerate() {
                    *o += (w[0] * r0[j] + w[1] * r1[j]) + (w[2] * r2[j] + w[3] * r3[j]);
                }
            } else {
                for (r, &vi) in block.chunks_exact(n).zip(w) {
                    if vi != 0. {
                        axpy(vi, r, &mut out);
                    }
                }
            }
        }
        for (r, &vi) in rows.remainder().chunks_exact(n).zip(last_weights) {
            if vi != 0. {
                axpy(vi, r, &mut out);
            }
        }
        out
    }

    pub fn col_dots(&self, v: &[f64]) -> Vec<f64> {
        self.tmatvec(v)
    }

    pub fn map(&self, f: impl Fn(f64) -> f64) -> Mat {
        let mut data = buffer::storage(self.data.len());
        data.extend(self.data.iter().map(|&x| f(x)));
        Mat { rows: self.rows, cols: self.cols, data }
    }

    pub fn scale(&mut self, factor: f64) {
        for x in &mut self.data {
            *x *= factor;
        }
    }

    pub fn is_finite(&self) -> bool {
        all_finite(&self.data)
    }

    pub fn col_norms(&self) -> Vec<f64> {
        let mut out = vec![0.; self.cols];
        if self.cols == 0 {
            return out;
        }
        for (b, band) in out.chunks_mut(8).enumerate() {
            let from = 8 * b;
            if let Some(band) = band.first_chunk_mut::<8>() {
                *band = self.band_norms(from);
                continue;
            }
            let whole = band.len() - band.len() % 4;
            if let Some(four) = band.first_chunk_mut::<4>() {
                *four = self.band_norms(from);
            }
            for (j, norm) in band.iter_mut().enumerate().skip(whole) {
                [*norm] = self.band_norms(from + j);
            }
        }
        out
    }

    #[inline(always)]
    fn band_norms<const W: usize>(&self, from: usize) -> [f64; W] {
        let mut sums = [0f64; W];
        for r in self.data.chunks_exact(self.cols) {
            let band = r[from..].first_chunk::<W>().expect("the band lies inside the row");
            for (sum, &x) in sums.iter_mut().zip(band) {
                *sum += x * x;
            }
        }
        sums.map(f64::sqrt)
    }

    pub fn row_norms(&self) -> Vec<f64> {
        self.row_iter().map(norm).collect()
    }

    pub fn norm(&self) -> f64 {
        norm(&self.data)
    }
}

impl Index<(usize, usize)> for Mat {
    type Output = f64;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        debug_assert!(i < self.rows && j < self.cols);
        &self.data[i * self.cols + j]
    }
}

impl IndexMut<(usize, usize)> for Mat {
    #[inline]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        debug_assert!(i < self.rows && j < self.cols);
        &mut self.data[i * self.cols + j]
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let b = &b[..a.len()];
    system_blas! {
        if a.len() >= SYSTEM_DOT_MIN_LEN && crate::backend::system() {
            return crate::accelerate::ddot(a, b);
        }
    }
    let mut acc = [0f64; 8];
    let ((xs, x_tail), (ys, y_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut tail = 0.;
    for (x, y) in x_tail.iter().zip(y_tail) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

pub fn norm(v: &[f64]) -> f64 {
    let ss = dot(v, v);
    if (1e-270..1e270).contains(&ss) {
        return ss.sqrt();
    }
    let peak = v.iter().fold(0f64, |m, x| m.max(x.abs()));
    if peak == 0. || !peak.is_finite() {
        return if v.iter().any(|x| x.is_nan()) { f64::NAN } else { peak };
    }
    if (1e-140..1e140).contains(&peak) {
        return ss.sqrt();
    }
    peak * v.iter().map(|x| (x / peak) * (x / peak)).sum::<f64>().sqrt()
}

#[inline]
pub fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

pub fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

pub fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    pairwise_sum(v) / v.len() as f64
}

pub fn std(v: &[f64]) -> f64 {
    variance(v).sqrt()
}

pub fn variance(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let m = mean(v);
    pairwise_sum_of(v, &|x| (x - m) * (x - m)) / v.len() as f64
}

pub fn pairwise_sum(v: &[f64]) -> f64 {
    pairwise_sum_of(v, &|x| x)
}

fn pairwise_sum_of(v: &[f64], term: &impl Fn(f64) -> f64) -> f64 {
    let n = v.len();
    if n > 128 {
        let mut half = n / 2;
        half -= half % 8;
        return pairwise_sum_of(&v[..half], term) + pairwise_sum_of(&v[half..], term);
    }
    let Some((first, rest)) = v.split_first_chunk::<8>() else {
        return v.iter().map(|&x| term(x)).reduce(|acc, x| acc + x).unwrap_or(0.);
    };
    let mut r = first.map(term);
    let (blocks, tail) = rest.as_chunks::<8>();
    for block in blocks {
        for (r, &x) in r.iter_mut().zip(block) {
            *r += term(x);
        }
    }
    let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    tail.iter().fold(sum, |sum, &x| sum + term(x))
}

pub fn ptp(v: &[f64]) -> f64 {
    let (blocks, tail) = v.as_chunks::<8>();
    let (mut lo, mut hi) = ([f64::INFINITY; 8], [f64::NEG_INFINITY; 8]);
    let mut numbers = true;
    for block in blocks {
        lo = std::array::from_fn(|l| lo[l].min(block[l]));
        hi = std::array::from_fn(|l| hi[l].max(block[l]));
        numbers &= block.iter().fold(true, |all, x| all & !x.is_nan());
    }
    if !numbers || tail.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let least = lo.iter().chain(tail).fold(f64::INFINITY, |m, &x| m.min(x));
    let most = hi.iter().chain(tail).fold(f64::NEG_INFINITY, |m, &x| m.max(x));
    most - least
}

pub fn max_abs(v: &[f64]) -> f64 {
    let magnitude = |v: f64| v.abs().to_bits();
    let (blocks, tail) = v.as_chunks::<16>();
    let mut peaks = [0u64; 16];
    for block in blocks {
        for (peak, &v) in peaks.iter_mut().zip(block) {
            *peak = magnitude(v).max(*peak);
        }
    }
    let peak = f64::from_bits(peaks.into_iter().chain(tail.iter().map(|&v| magnitude(v))).fold(0, u64::max));
    if peak.is_nan() { f64::NAN } else { peak }
}

pub fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x > v[best] {
            best = i;
        }
    }
    best
}

pub fn argmin(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            return i;
        }
        if x < v[best] {
            best = i;
        }
    }
    best
}

pub fn all_finite(v: &[f64]) -> bool {
    v.chunks(1024).all(|block| {
        let (groups, tail) = block.as_chunks::<16>();
        let mut acc = [0f64; 16];
        for group in groups {
            for (a, &x) in acc.iter_mut().zip(group) {
                *a = crate::kernels::fused(x, 0., *a);
            }
        }
        acc.iter().chain(tail).fold(0., |sum, &x| crate::kernels::fused(x, 0., sum)) == 0.
    })
}

pub fn allclose(a: &[f64], b: &[f64], rtol: f64, atol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| if x.is_finite() && y.is_finite() { (x - y).abs() <= atol + rtol * y.abs() } else { x == y })
}

pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    let mid = s.len() / 2;
    let (_, hi, _) = s.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
    let hi = *hi;
    if s.len() % 2 == 1 {
        return hi;
    }
    let lo = s[..mid].iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x));
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sort::argsort;

    #[test]
    fn matmul_and_transposed_products_agree() {
        let a = Mat::from_rows(&[[1., 2., 3.], [4., 5., 6.]]);
        let b = Mat::from_rows(&[[1., 0.], [0., 1.], [2., -1.]]);
        assert_eq!(a.matmul(&b), Mat::from_rows(&[[7., -1.], [16., -1.]]));
        assert_eq!(a.matvec(&[1., 1., 1.]), vec![6., 15.]);
        assert_eq!(a.tmatvec(&[1., 2.]), a.t().matvec(&[1., 2.]));
    }

    #[test]
    fn stacking_handles_empty_shapes() {
        let empty = Mat::zeros(3, 0);
        assert_eq!(empty.row_iter().count(), 3);
        let a = Mat::from_cols(&[[1., 2., 3.]]);
        assert_eq!(Mat::hstack(&[&empty, &a]), a);
        assert_eq!(Mat::vstack(&[&a, &a]).shape(), (6, 1));
    }

    #[test]
    fn allclose_is_relative_to_the_reference_and_rejects_nan() {
        assert!(allclose(&[1. + 1e-9], &[1.], 1e-8, 0.));
        assert!(!allclose(&[1. + 1e-7], &[1.], 1e-8, 0.));
        assert!(!allclose(&[f64::NAN], &[f64::NAN], 1e-8, 1.));
        assert!(allclose(&[f64::INFINITY], &[f64::INFINITY], 1e-8, 0.));
        assert!(!allclose(&[f64::INFINITY], &[f64::NEG_INFINITY], 1e-8, 0.));
    }

    #[test]
    fn norm_survives_extreme_scales() {
        assert!((norm(&[3e200, 4e200]) / 5e200 - 1.).abs() < 1e-15);
        assert!((norm(&[3e-200, 4e-200]) / 5e-200 - 1.).abs() < 1e-15);
        assert_eq!(norm(&[]), 0.);
    }

    #[test]
    fn order_statistics_follow_numpy() {
        assert_eq!(median(&[3., 1., 2., 10.]), 2.5);
        assert_eq!(argsort(&[2., f64::NAN, 1., 2.]), vec![2, 0, 3, 1]);
        assert_eq!(argmax(&[1., 3., 3.]), 1);
        assert_eq!(ptp(&[1., -2., 5.]), 7.);
    }
}
