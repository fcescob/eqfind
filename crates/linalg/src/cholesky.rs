use crate::buffer::Buffer;
use crate::error::LinAlgError;
use crate::kernels::{ColMat, SAFE_MIN, for_each_column, iamax};
use crate::mat::{Mat, axpy, dot};
use crate::triangular::{latrs, norm1_estimate, rscl};
use faer::linalg::matmul::matmul as gemm;
use faer::linalg::matmul::triangular::{self, BlockStructure};
use faer::{Accum, MatMut, MatRef, Par};

const FACTOR_BASE: usize = 128;
const SOLVE_BASE: usize = 16;
const TOGETHER_MIN: usize = 8;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_CHOLESKY_MIN_ORDER: usize = 64;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_CHOLESKY_LOWER_MIN_ORDER: usize = 96;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_CHOLESKY_SOLVE_MIN_COLUMNS: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub struct CholeskyFactor {
    n: usize,
    l: Vec<f64>,
    lower: bool,
}

fn factor_unblocked(l: &mut [f64], n: usize, lo: usize, hi: usize) -> Result<(), LinAlgError> {
    for j in lo..hi {
        let (done, rest) = l.split_at_mut((j + 1) * n);
        let row_j = &mut done[j * n..];
        let ajj = row_j[j] - dot(&row_j[lo..j], &row_j[lo..j]);
        row_j[j] = ajj;
        if ajj <= 0. || ajj.is_nan() {
            return Err(LinAlgError::NotPositiveDefinite);
        }
        let ajj = ajj.sqrt();
        row_j[j] = ajj;
        let r = 1. / ajj;
        let head = &row_j[lo..j];
        for row_i in rest[..(hi - j - 1) * n].chunks_exact_mut(n) {
            row_i[j] = (row_i[j] - dot(&row_i[lo..j], head)) * r;
        }
    }
    Ok(())
}

fn solve_right_transposed(l: &[f64], x: &mut [f64], n: usize, lo: usize, hi: usize) {
    if hi - lo < FACTOR_BASE {
        let mut reciprocal = [0f64; FACTOR_BASE];
        for (r, c) in reciprocal.iter_mut().zip(lo..hi) {
            *r = 1. / l[c * n + c];
        }
        for row in x.chunks_exact_mut(n) {
            for c in lo..hi {
                row[c] = (row[c] - dot(&row[lo..c], &l[c * n + lo..c * n + c])) * reciprocal[c - lo];
            }
        }
        return;
    }
    let mid = lo + (hi - lo) / 2;
    solve_right_transposed(l, x, n, lo, mid);
    let (x1, x2) = MatMut::from_row_major_slice_mut(x, x.len() / n, n).split_at_col_mut(mid);
    let l21 = MatRef::from_row_major_slice(&l[mid * n..hi * n], hi - mid, n).subcols(lo, mid - lo);
    gemm(x2.subcols_mut(0, hi - mid), Accum::Add, x1.as_ref().subcols(lo, mid - lo), l21.transpose(), -1., Par::Seq);
    solve_right_transposed(l, x, n, mid, hi);
}

fn factor_block(l: &mut [f64], n: usize, lo: usize, hi: usize) -> Result<(), LinAlgError> {
    if hi - lo < FACTOR_BASE {
        return factor_unblocked(l, n, lo, hi);
    }
    let mid = lo + (hi - lo) / 2;
    factor_block(l, n, lo, mid)?;
    let (top, bottom) = l.split_at_mut(mid * n);
    let below = &mut bottom[..(hi - mid) * n];
    solve_right_transposed(top, below, n, lo, mid);
    let (left, right) = MatMut::from_row_major_slice_mut(below, hi - mid, n).split_at_col_mut(mid);
    let a21 = left.as_ref().subcols(lo, mid - lo);
    triangular::matmul(
        right.subcols_mut(0, hi - mid),
        BlockStructure::TriangularLower,
        Accum::Add,
        a21,
        BlockStructure::Rectangular,
        a21.transpose(),
        BlockStructure::Rectangular,
        -1.,
        Par::Seq,
    );
    factor_block(l, n, mid, hi)
}

impl CholeskyFactor {
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    fn system(a: &Mat, lower: bool) -> Result<Self, LinAlgError> {
        let n = a.rows();
        let mut column_major = vec![0.; n * n];
        crate::kernels::transpose_into(a.as_slice(), n, n, &mut column_major);
        if crate::accelerate::dpotrf(!lower, n, &mut column_major) != 0 {
            return Err(LinAlgError::NotPositiveDefinite);
        }
        let mut l = if lower {
            let mut rows = vec![0.; n * n];
            crate::kernels::transpose_into(&column_major, n, n, &mut rows);
            rows
        } else {
            column_major
        };
        for (i, row) in l.chunks_exact_mut(n).enumerate() {
            row[i + 1..].fill(0.);
        }
        Ok(Self { n, l, lower })
    }

    pub fn new(a: &Mat, lower: bool) -> Result<Self, LinAlgError> {
        let n = a.rows();
        if a.cols() != n {
            return Err(LinAlgError::Shape);
        }
        system_blas! {
            if n >= (if lower { SYSTEM_CHOLESKY_LOWER_MIN_ORDER } else { SYSTEM_CHOLESKY_MIN_ORDER })
                && crate::backend::system()
                && crate::triangular::triangle_is_finite(a, lower)
            {
                return Self::system(a, lower);
            }
        }
        let mut l = vec![0.; n * n];
        for i in 0..n {
            for j in 0..=i {
                l[i * n + j] = if lower { a[(i, j)] } else { a[(j, i)] };
            }
        }
        factor_block(&mut l, n, 0, n)?;
        Ok(Self { n, l, lower })
    }

    pub fn from_factor(c: &Mat, lower: bool) -> Result<Self, LinAlgError> {
        let n = c.rows();
        if c.cols() != n {
            return Err(LinAlgError::Shape);
        }
        let mut l = vec![0.; n * n];
        for i in 0..n {
            for j in 0..=i {
                l[i * n + j] = if lower { c[(i, j)] } else { c[(j, i)] };
            }
        }
        Ok(Self { n, l, lower })
    }

    pub fn dim(&self) -> usize {
        self.n
    }

    pub fn is_lower(&self) -> bool {
        self.lower
    }

    pub fn factor(&self) -> Mat {
        let lower = Mat::from_vec(self.n, self.n, self.l.clone());
        if self.lower { lower } else { lower.t() }
    }

    #[inline]
    fn row(&self, i: usize) -> &[f64] {
        &self.l[i * self.n..(i + 1) * self.n]
    }

    fn solve_in_place(&self, x: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            let row = self.row(i);
            x[i] = (x[i] - dot(&row[..i], &x[..i])) / row[i];
        }
        for j in (0..n).rev() {
            let row = self.row(j);
            let (head, tail) = x.split_at_mut(j);
            tail[0] /= row[j];
            axpy(-tail[0], &row[..j], head);
        }
    }

    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    fn system_solves(&self, columns: usize) -> bool {
        self.n >= SYSTEM_CHOLESKY_MIN_ORDER && columns >= SYSTEM_CHOLESKY_SOLVE_MIN_COLUMNS && crate::backend::system()
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        assert_eq!(b.len(), self.n, "right-hand side does not match the factor");
        let mut x = b.to_vec();
        self.solve_in_place(&mut x);
        x
    }

    fn below(&self, lo: usize, mid: usize, hi: usize) -> MatRef<'_, f64> {
        MatRef::from_row_major_slice(&self.l[mid * self.n..hi * self.n], hi - mid, self.n).subcols(lo, mid - lo)
    }

    fn forward_rows(&self, b: &mut [f64], w: usize, lo: usize, hi: usize, triangular: bool) {
        if hi - lo < SOLVE_BASE {
            let live = if triangular { hi } else { w };
            for i in lo..hi {
                let (above, at) = b.split_at_mut(i * w);
                let (row, li) = (&mut at[..live], self.row(i));
                for p in lo..i {
                    axpy(-li[p], &above[p * w..p * w + live], row);
                }
                row.iter_mut().for_each(|v| *v /= li[i]);
            }
            return;
        }
        let mid = lo + (hi - lo) / 2;
        self.forward_rows(b, w, lo, mid, triangular);
        let live = if triangular { mid } else { w };
        let (top, bottom) = b.split_at_mut(mid * w);
        let solved = MatRef::from_row_major_slice(&top[lo * w..], mid - lo, w).subcols(0, live);
        let rest = MatMut::from_row_major_slice_mut(&mut bottom[..(hi - mid) * w], hi - mid, w).subcols_mut(0, live);
        gemm(rest, Accum::Add, self.below(lo, mid, hi), solved, -1., Par::Seq);
        self.forward_rows(b, w, mid, hi, triangular);
    }

    fn backward_rows(&self, b: &mut [f64], w: usize, lo: usize, hi: usize) {
        let n = self.n;
        if hi - lo < SOLVE_BASE {
            for i in (lo..hi).rev() {
                let (at, below) = b.split_at_mut((i + 1) * w);
                let row = &mut at[i * w..];
                for (p, solved) in (i + 1..hi).zip(below.chunks_exact(w)) {
                    axpy(-self.l[p * n + i], solved, row);
                }
                let d = self.l[i * n + i];
                row.iter_mut().for_each(|v| *v /= d);
            }
            return;
        }
        let mid = lo + (hi - lo) / 2;
        self.backward_rows(b, w, mid, hi);
        let (top, bottom) = b.split_at_mut(mid * w);
        let solved = MatRef::from_row_major_slice(&bottom[..(hi - mid) * w], hi - mid, w);
        let rest = MatMut::from_row_major_slice_mut(&mut top[lo * w..], mid - lo, w);
        gemm(rest, Accum::Add, self.below(lo, mid, hi).transpose(), solved, -1., Par::Seq);
        self.backward_rows(b, w, lo, mid);
    }

    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    fn system_solve_columns(&self, w: usize, mut columns: Vec<f64>) -> Mat {
        let n = self.n;
        if self.lower {
            let mut l_cm = vec![0.; n * n];
            crate::kernels::transpose_into(&self.l, n, n, &mut l_cm);
            crate::accelerate::dpotrs(false, n, w, &l_cm, &mut columns);
        } else {
            crate::accelerate::dpotrs(true, n, w, &self.l, &mut columns);
        }
        let mut out = Mat::zeros(n, w);
        crate::kernels::transpose_into(&columns, w, n, out.as_mut_slice());
        out
    }

    pub fn solve_mat(&self, b: &Mat) -> Mat {
        assert_eq!(b.rows(), self.n, "right-hand side does not match the factor");
        let (n, w) = b.shape();
        system_blas! {
            if self.system_solves(w) && crate::mat::all_finite(&self.l) && b.is_finite() {
                let mut columns = vec![0.; n * w];
                crate::kernels::transpose_into(b.as_slice(), n, w, &mut columns);
                return self.system_solve_columns(w, columns);
            }
        }
        let mut out = b.clone();
        if w >= TOGETHER_MIN {
            self.forward_rows(out.as_mut_slice(), w, 0, n, false);
            self.backward_rows(out.as_mut_slice(), w, 0, n);
        } else {
            for_each_column(&mut out, |col| self.solve_in_place(col));
        }
        out
    }

    pub fn inverse(&self) -> Mat {
        let n = self.n;
        let mut out = Mat::identity(n);
        system_blas! {
            if self.system_solves(n) && crate::mat::all_finite(&self.l) {
                return self.system_solve_columns(n, out.into_vec());
            }
        }
        let finite = self.l.iter().all(|v| v.is_finite());
        if n < TOGETHER_MIN || !finite {
            return self.solve_mat(&out);
        }
        self.forward_rows(out.as_mut_slice(), n, 0, n, true);
        self.backward_rows(out.as_mut_slice(), n, 0, n);
        out
    }

    pub fn rcond(&self, anorm: f64) -> f64 {
        let n = self.n;
        if n == 0 {
            return 1.;
        }
        if anorm == 0. {
            return 0.;
        }
        let u = ColMat { m: n, n, data: Buffer::copy_of(&self.l) };
        let mut cnorm = vec![0.; n];
        let mut have_cnorm = false;
        let est = norm1_estimate(n, |x, _| {
            let scale_l = latrs(true, true, &u, x, &mut cnorm, &mut have_cnorm);
            let scale_u = latrs(true, false, &u, x, &mut cnorm, &mut have_cnorm);
            let scale = scale_l * scale_u;
            if scale != 1. {
                let xnorm = x[iamax(x)].abs();
                if scale < xnorm * SAFE_MIN || scale == 0. {
                    return false;
                }
                rscl(scale, x);
            }
            true
        });
        match est {
            Some(ainvnm) if ainvnm != 0. => (1. / ainvnm) / anorm,
            _ => 0.,
        }
    }
}

pub fn cholesky(a: &Mat) -> Result<Mat, LinAlgError> {
    Ok(CholeskyFactor::new(a, true)?.factor())
}

pub fn cholesky_upper(a: &Mat) -> Result<Mat, LinAlgError> {
    Ok(CholeskyFactor::new(a, false)?.factor())
}

pub fn cho_factor(a: &Mat, lower: bool) -> Result<CholeskyFactor, LinAlgError> {
    CholeskyFactor::new(a, lower)
}

pub fn cho_solve(c: &CholeskyFactor, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    if b.len() != c.n {
        return Err(LinAlgError::Shape);
    }
    Ok(c.solve(b))
}

pub fn cho_solve_mat(c: &CholeskyFactor, b: &Mat) -> Result<Mat, LinAlgError> {
    if b.rows() != c.n {
        return Err(LinAlgError::Shape);
    }
    Ok(c.solve_mat(b))
}

pub fn solve_pos(a: &Mat, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    cho_solve(&CholeskyFactor::new(a, false)?, b)
}

pub fn solve_pos_mat(a: &Mat, b: &Mat) -> Result<Mat, LinAlgError> {
    cho_solve_mat(&CholeskyFactor::new(a, false)?, b)
}

pub fn pocon(c: &Mat, lower: bool, anorm: f64) -> Result<f64, LinAlgError> {
    Ok(CholeskyFactor::from_factor(c, lower)?.rcond(anorm))
}
