use crate::cholesky::CholeskyFactor;
use crate::error::LinAlgError;
use crate::kernels::{SAFE_MIN, for_each_column};
use crate::mat::{Mat, axpy, dot};
use crate::triangular::{solve_triangular, solve_triangular_mat};

#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_LU_MIN_ORDER: usize = 80;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_INV_MIN_ORDER: usize = 8;

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_route(a: &Mat, min_order: usize) -> bool {
    a.rows() == a.cols() && a.rows() >= min_order && crate::backend::system() && a.is_finite()
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_gesv(a: &Mat, nrhs: usize, b: &mut [f64]) -> Result<(), LinAlgError> {
    let n = a.rows();
    let mut lu = vec![0.; n * n];
    crate::kernels::transpose_into(a.as_slice(), n, n, &mut lu);
    match crate::accelerate::dgesv(n, nrhs, &mut lu, b) {
        0 => Ok(()),
        _ => Err(LinAlgError::Singular),
    }
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_gesv_columns(a: &Mat, w: usize, mut columns: Vec<f64>) -> Result<Mat, LinAlgError> {
    let n = a.rows();
    system_gesv(a, w, &mut columns)?;
    let mut x = Mat::zeros(n, w);
    crate::kernels::transpose_into(&columns, w, n, x.as_mut_slice());
    Ok(x)
}

#[derive(Clone, Debug)]
pub(crate) struct Lu {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    info: usize,
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    column_major: bool,
}

impl Lu {
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    fn system(a: &Mat) -> Self {
        let n = a.rows();
        let mut lu = vec![0.; n * n];
        crate::kernels::transpose_into(a.as_slice(), n, n, &mut lu);
        let mut piv = vec![0; n];
        let info = crate::accelerate::dgetrf(n, &mut lu, &mut piv);
        Self { n, lu, piv, info, column_major: true }
    }

    pub fn new(a: &Mat) -> Result<Self, LinAlgError> {
        let n = a.rows();
        if a.cols() != n {
            return Err(LinAlgError::Shape);
        }
        system_blas! {
            if n >= SYSTEM_LU_MIN_ORDER && crate::backend::system() && a.is_finite() {
                return Ok(Self::system(a));
            }
        }
        let mut lu = a.as_slice().to_vec();
        let mut piv = vec![0; n];
        let mut info = 0;
        for j in 0..n {
            let mut jp = j;
            let mut peak = lu[j * n + j].abs();
            for i in j + 1..n {
                let v = lu[i * n + j].abs();
                if v > peak {
                    peak = v;
                    jp = i;
                }
            }
            piv[j] = jp;
            if lu[jp * n + j] != 0. {
                if jp != j {
                    let (top, bottom) = lu.split_at_mut(jp * n);
                    top[j * n..(j + 1) * n].swap_with_slice(&mut bottom[..n]);
                }
                let pivot = lu[j * n + j];
                if pivot.abs() >= SAFE_MIN {
                    let r = 1. / pivot;
                    for i in j + 1..n {
                        lu[i * n + j] *= r;
                    }
                } else {
                    for i in j + 1..n {
                        lu[i * n + j] /= pivot;
                    }
                }
            } else if info == 0 {
                info = j + 1;
            }
            let (top, bottom) = lu.split_at_mut((j + 1) * n);
            let pivot_row = &top[j * n + j + 1..];
            for row in bottom.chunks_exact_mut(n) {
                let l = row[j];
                if l != 0. {
                    axpy(-l, pivot_row, &mut row[j + 1..]);
                }
            }
        }
        Ok(Self {
            n,
            lu,
            piv,
            info,
            #[cfg(all(target_os = "macos", feature = "accelerate"))]
            column_major: false,
        })
    }

    #[inline]
    fn row(&self, i: usize) -> &[f64] {
        &self.lu[i * self.n..(i + 1) * self.n]
    }

    pub fn is_singular(&self) -> bool {
        self.info != 0
    }

    pub fn solve_in_place(&self, b: &mut [f64]) {
        let n = self.n;
        system_blas! {
            if self.column_major {
                return crate::accelerate::dgetrs(false, n, 1, &self.lu, &self.piv, b);
            }
        }
        for (i, &p) in self.piv.iter().enumerate() {
            b.swap(i, p);
        }
        for i in 1..n {
            b[i] -= dot(&self.row(i)[..i], &b[..i]);
        }
        for i in (0..n).rev() {
            let row = self.row(i);
            b[i] = (b[i] - dot(&row[i + 1..], &b[i + 1..])) / row[i];
        }
    }

    pub fn solve_transposed_in_place(&self, b: &mut [f64]) {
        let n = self.n;
        system_blas! {
            if self.column_major {
                return crate::accelerate::dgetrs(true, n, 1, &self.lu, &self.piv, b);
            }
        }
        for i in 0..n {
            let row = self.row(i);
            let (head, tail) = b.split_at_mut(i + 1);
            head[i] /= row[i];
            axpy(-head[i], &row[i + 1..], tail);
        }
        for i in (1..n).rev() {
            let (head, tail) = b.split_at_mut(i);
            axpy(-tail[0], &self.row(i)[..i], head);
        }
        for (i, &p) in self.piv.iter().enumerate().rev() {
            b.swap(i, p);
        }
    }

    pub fn solve_rows_transposed(&self, rows: &mut Mat) {
        system_blas! {
            if self.column_major && rows.rows() > 0 {
                return crate::accelerate::dgetrs(true, self.n, rows.rows(), &self.lu, &self.piv, rows.as_mut_slice());
            }
        }
        for i in 0..rows.rows() {
            self.solve_transposed_in_place(rows.row_mut(i));
        }
    }

    pub fn solve_mat_in_place(&self, b: &mut Mat) {
        system_blas! {
            if self.column_major && b.cols() > 0 {
                let (n, w) = b.shape();
                let mut columns = vec![0.; n * w];
                crate::kernels::transpose_into(b.as_slice(), n, w, &mut columns);
                crate::accelerate::dgetrs(false, n, w, &self.lu, &self.piv, &mut columns);
                return crate::kernels::transpose_into(&columns, w, n, b.as_mut_slice());
            }
        }
        for_each_column(b, |col| self.solve_in_place(col));
    }

    pub fn slogdet(&self) -> (f64, f64) {
        if self.info != 0 {
            return (0., f64::NEG_INFINITY);
        }
        let swaps = self.piv.iter().enumerate().filter(|&(i, &p)| p != i).count();
        let mut sign = if swaps % 2 == 1 { -1. } else { 1. };
        let mut logdet = 0.;
        for i in 0..self.n {
            let mut d = self.lu[i * self.n + i];
            if d < 0. {
                sign = -sign;
                d = -d;
            }
            logdet += d.ln();
        }
        (sign, logdet)
    }
}

fn lu_solve(a: &Mat, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    let lu = Lu::new(a)?;
    if lu.is_singular() {
        return Err(LinAlgError::Singular);
    }
    let mut x = b.to_vec();
    lu.solve_in_place(&mut x);
    Ok(x)
}

fn lu_solve_mat(a: &Mat, mut x: Mat) -> Result<Mat, LinAlgError> {
    let lu = Lu::new(a)?;
    if lu.is_singular() {
        return Err(LinAlgError::Singular);
    }
    lu.solve_mat_in_place(&mut x);
    Ok(x)
}

pub fn solve(a: &Mat, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    if a.rows() != b.len() {
        return Err(LinAlgError::Shape);
    }
    system_blas! {
        if system_route(a, SYSTEM_LU_MIN_ORDER) {
            let mut x = b.to_vec();
            system_gesv(a, 1, &mut x)?;
            return Ok(x);
        }
    }
    lu_solve(a, b)
}

pub fn solve_mat(a: &Mat, b: &Mat) -> Result<Mat, LinAlgError> {
    if a.rows() != b.rows() {
        return Err(LinAlgError::Shape);
    }
    system_blas! {
        let (n, w) = b.shape();
        if w > 0 && system_route(a, SYSTEM_LU_MIN_ORDER) {
            let mut columns = vec![0.; n * w];
            crate::kernels::transpose_into(b.as_slice(), n, w, &mut columns);
            return system_gesv_columns(a, w, columns);
        }
    }
    lu_solve_mat(a, b.clone())
}

pub fn inv(a: &Mat) -> Result<Mat, LinAlgError> {
    let identity = Mat::identity(a.rows());
    system_blas! {
        if system_route(a, SYSTEM_INV_MIN_ORDER) {
            return system_gesv_columns(a, a.rows(), identity.into_vec());
        }
    }
    lu_solve_mat(a, identity)
}

pub fn slogdet(a: &Mat) -> Result<(f64, f64), LinAlgError> {
    Ok(Lu::new(a)?.slogdet())
}

pub fn det(a: &Mat) -> Result<f64, LinAlgError> {
    let (sign, logdet) = slogdet(a)?;
    Ok(sign * logdet.exp())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Structure {
    Diagonal,
    Upper,
    Lower,
    Symmetric,
    General,
}

fn detect_structure(a: &Mat) -> Structure {
    let n = a.rows();
    let (mut lower_band, mut upper_band, mut symmetric) = (0usize, 0usize, true);
    for i in 0..n {
        let row = a.row(i);
        for j in 0..i {
            let (below, above) = (row[j], a[(j, i)]);
            if below != 0. {
                lower_band = lower_band.max(i - j);
            }
            if above != 0. {
                upper_band = upper_band.max(i - j);
            }
            symmetric &= below == above;
        }
    }
    match (lower_band, upper_band) {
        (0, 0) => Structure::Diagonal,
        (1, 1) if n > 3 => Structure::General,
        (0, _) => Structure::Upper,
        (_, 0) => Structure::Lower,
        _ if symmetric => Structure::Symmetric,
        _ => Structure::General,
    }
}

pub fn solve_structured(a: &Mat, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    let n = a.rows();
    if a.cols() != n || b.len() != n {
        return Err(LinAlgError::Shape);
    }
    if n == 1 {
        let d = a[(0, 0)];
        return if d == 0. { Err(LinAlgError::Singular) } else { Ok(vec![b[0] / d]) };
    }
    match detect_structure(a) {
        Structure::Diagonal => {
            let mut x = b.to_vec();
            for (i, v) in x.iter_mut().enumerate() {
                let d = a[(i, i)];
                if d == 0. {
                    return Err(LinAlgError::Singular);
                }
                *v *= 1. / d;
            }
            Ok(x)
        }
        Structure::Upper => solve_triangular(a, b, false, false),
        Structure::Lower => solve_triangular(a, b, true, false),
        Structure::Symmetric => match CholeskyFactor::new(a, false) {
            Ok(f) => Ok(f.solve(b)),
            Err(_) => lu_solve(a, b),
        },
        Structure::General => lu_solve(a, b),
    }
}

pub fn solve_structured_mat(a: &Mat, b: &Mat) -> Result<Mat, LinAlgError> {
    let n = a.rows();
    if a.cols() != n || b.rows() != n {
        return Err(LinAlgError::Shape);
    }
    if n == 1 {
        let d = a[(0, 0)];
        return if d == 0. { Err(LinAlgError::Singular) } else { Ok(b.map(|v| v / d)) };
    }
    match detect_structure(a) {
        Structure::Diagonal => {
            let mut x = b.clone();
            for i in 0..n {
                let d = a[(i, i)];
                if d == 0. {
                    return Err(LinAlgError::Singular);
                }
                let r = 1. / d;
                x.row_mut(i).iter_mut().for_each(|v| *v *= r);
            }
            Ok(x)
        }
        Structure::Upper => solve_triangular_mat(a, b, false, false),
        Structure::Lower => solve_triangular_mat(a, b, true, false),
        Structure::Symmetric => match CholeskyFactor::new(a, false) {
            Ok(f) => Ok(f.solve_mat(b)),
            Err(_) => lu_solve_mat(a, b.clone()),
        },
        Structure::General => lu_solve_mat(a, b.clone()),
    }
}
