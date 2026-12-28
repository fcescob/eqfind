use crate::cholesky::CholeskyFactor;
use crate::error::LinAlgError;
use crate::kernels::{ColMat, lapy2, nrm2, scal, scratch, transpose_into};
use crate::mat::Mat;
use crate::triangular::solve_triangular_mat;
use faer::diag::DiagMut;
use faer::dyn_stack::MemStack;
use faer::linalg::evd::{self as fevd, ComputeEigenvectors};
use faer::linalg::gevd as fgevd;
use faer::{Auto, MatMut, MatRef, Par, Spec};
use std::ops::Index;

#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_EIGH_MIN_ORDER: usize = 96;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_EIGVALSH_MIN_ORDER: usize = 8;

pub use num_complex::Complex64;

#[derive(Clone, Debug, PartialEq)]
pub struct CMat {
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}

impl CMat {
    pub fn from_vec(rows: usize, cols: usize, data: Vec<Complex64>) -> Self {
        assert_eq!(data.len(), rows * cols, "storage does not match {rows}x{cols}");
        Self { rows, cols, data }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn as_slice(&self) -> &[Complex64] {
        &self.data
    }

    pub fn col(&self, j: usize) -> Vec<Complex64> {
        assert!(j < self.cols);
        (0..self.rows).map(|i| self.data[i * self.cols + j]).collect()
    }

    pub fn re(&self) -> Mat {
        Mat::from_vec(self.rows, self.cols, self.data.iter().map(|z| z.re).collect())
    }

    pub fn im(&self) -> Mat {
        Mat::from_vec(self.rows, self.cols, self.data.iter().map(|z| z.im).collect())
    }

    pub fn is_real(&self) -> bool {
        self.data.iter().all(|z| z.im == 0.)
    }
}

impl Index<(usize, usize)> for CMat {
    type Output = Complex64;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &Complex64 {
        debug_assert!(i < self.rows && j < self.cols);
        &self.data[i * self.cols + j]
    }
}

fn triangle_non_finite(a: &Mat, lower: bool) -> (bool, bool) {
    let n = a.rows();
    let (mut nan, mut inf) = (false, false);
    for i in 0..n {
        let row = a.row(i);
        let part = if lower { &row[..i + 1] } else { &row[i..] };
        for v in part {
            nan |= v.is_nan();
            inf |= v.is_infinite();
        }
    }
    (nan, inf)
}

fn eigh_impl(a: &Mat, lower: bool, vectors: bool) -> Result<(Vec<f64>, Option<Mat>), LinAlgError> {
    let n = a.rows();
    if a.cols() != n {
        return Err(LinAlgError::Shape);
    }
    if n == 0 {
        return Ok((Vec::new(), vectors.then(|| Mat::zeros(0, 0))));
    }
    match triangle_non_finite(a, lower) {
        (true, _) => return Err(LinAlgError::NotConverged),
        (false, true) => return Ok((vec![f64::NAN; n], vectors.then(|| Mat::filled(n, n, f64::NAN)))),
        _ => {}
    }
    system_blas! {
        let min_order = if vectors { SYSTEM_EIGH_MIN_ORDER } else { SYSTEM_EIGVALSH_MIN_ORDER };
        if n >= min_order && crate::backend::system() {
            let mut a_cm = vec![0.; n * n];
            transpose_into(a.as_slice(), n, n, &mut a_cm);
            let mut w = vec![0.; n];
            if !crate::accelerate::dsyevd(vectors, !lower, n, &mut a_cm, &mut w) {
                return Err(LinAlgError::NotConverged);
            }
            let v = vectors.then(|| {
                let mut out = vec![0.; n * n];
                transpose_into(&a_cm, n, n, &mut out);
                Mat::from_vec(n, n, out)
            });
            return Ok((w, v));
        }
    }
    let view = if lower { MatRef::from_row_major_slice(a.as_slice(), n, n) } else { MatRef::from_column_major_slice(a.as_slice(), n, n) };
    let mut w = vec![0.; n];
    let mut u_cm = if vectors { vec![0.; n * n] } else { Vec::new() };
    let compute = if vectors { ComputeEigenvectors::Yes } else { ComputeEigenvectors::No };
    let mut buf = scratch(fevd::self_adjoint_evd_scratch::<f64>(n, compute, Par::Seq, Default::default()), n);
    fevd::self_adjoint_evd(
        view,
        DiagMut::from_slice_mut(&mut w),
        vectors.then(|| MatMut::from_column_major_slice_mut(&mut u_cm, n, n)),
        Par::Seq,
        MemStack::new(&mut buf),
        Default::default(),
    )
    .map_err(|_| LinAlgError::NotConverged)?;
    let v = vectors.then(|| {
        let mut out = vec![0.; n * n];
        transpose_into(&u_cm, n, n, &mut out);
        Mat::from_vec(n, n, out)
    });
    Ok((w, v))
}

pub fn eigh(a: &Mat) -> Result<(Vec<f64>, Mat), LinAlgError> {
    let (w, v) = eigh_impl(a, true, true)?;
    Ok((w, v.expect("eigenvectors were requested")))
}

pub fn eigh_upper(a: &Mat) -> Result<(Vec<f64>, Mat), LinAlgError> {
    let (w, v) = eigh_impl(a, false, true)?;
    Ok((w, v.expect("eigenvectors were requested")))
}

pub fn eigvalsh(a: &Mat) -> Result<Vec<f64>, LinAlgError> {
    Ok(eigh_impl(a, true, false)?.0)
}

pub fn eigvalsh_upper(a: &Mat) -> Result<Vec<f64>, LinAlgError> {
    Ok(eigh_impl(a, false, false)?.0)
}

pub fn eigh_generalized(a: &Mat, b: &Mat) -> Result<(Vec<f64>, Mat), LinAlgError> {
    let n = a.rows();
    if a.cols() != n || b.shape() != (n, n) {
        return Err(LinAlgError::Shape);
    }
    let chol = CholeskyFactor::new(b, true)?;
    let l = chol.factor();
    let full = Mat::from_fn(n, n, |i, j| if i >= j { a[(i, j)] } else { a[(j, i)] });
    let half = solve_triangular_mat(&l, &full, true, false)?;
    let c = solve_triangular_mat(&l, &half.t(), true, false)?;
    let (w, y) = eigh(&c)?;
    let x = solve_triangular_mat(&l, &y, true, true)?;
    Ok((w, x))
}

fn lartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0. {
        (1., 0., f)
    } else if f == 0. {
        (0., 1f64.copysign(g), g.abs())
    } else {
        let d = lapy2(f, g);
        let r = d.copysign(f);
        (f.abs() / d, g / r, r)
    }
}

fn unpack_eigenvectors(n: usize, re: &mut [f64], im: &mut [f64], v: &mut [f64]) -> CMat {
    let mut out = vec![Complex64::new(0., 0.); n * n];
    let mut j = 0;
    while j < n {
        if im[j] == 0. {
            for i in 0..n {
                out[i * n + j] = Complex64::new(v[j * n + i], 0.);
            }
            j += 1;
        } else {
            if im[j] < 0. {
                im.swap(j, j + 1);
                re.swap(j, j + 1);
                scal(-1., &mut v[(j + 1) * n..(j + 2) * n]);
            }
            for i in 0..n {
                let (x, y) = (v[j * n + i], v[(j + 1) * n + i]);
                out[i * n + j] = Complex64::new(x, y);
                out[i * n + j + 1] = Complex64::new(x, -y);
            }
            j += 2;
        }
    }
    CMat { rows: n, cols: n, data: out }
}

fn normalize_geev(n: usize, im: &[f64], v: &mut [f64]) {
    let mut j = 0;
    while j < n {
        if im[j] == 0. {
            let col = &mut v[j * n..(j + 1) * n];
            let scl = 1. / nrm2(col);
            scal(scl, col);
            j += 1;
        } else {
            let (x, y) = v[j * n..(j + 2) * n].split_at_mut(n);
            let scl = 1. / lapy2(nrm2(x), nrm2(y));
            scal(scl, x);
            scal(scl, y);
            let mut k = 0;
            let mut peak = x[0] * x[0] + y[0] * y[0];
            for i in 1..n {
                let mag = x[i] * x[i] + y[i] * y[i];
                if mag > peak {
                    peak = mag;
                    k = i;
                }
            }
            let (cs, sn, _) = lartg(x[k], y[k]);
            for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                let t = cs * *xi + sn * *yi;
                *yi = cs * *yi - sn * *xi;
                *xi = t;
            }
            y[k] = 0.;
            j += 2;
        }
    }
}

fn balance(a: &mut Mat) -> (usize, usize, Vec<f64>) {
    const SCLFAC: f64 = 2.;
    const FACTOR: f64 = 0.95;
    let n = a.rows();
    let mut scale = vec![1.; n];
    let (mut k, mut l) = (0, n);
    let exchange = |a: &mut Mat, i: usize, j: usize, k: usize, l: usize| {
        for r in 0..l {
            a.row_mut(r).swap(i, j);
        }
        let data = a.as_mut_slice();
        for c in k..n {
            data.swap(i * n + c, j * n + c);
        }
    };
    let mut found = true;
    while found {
        found = false;
        let rows = l;
        for i in (0..rows).rev() {
            if (0..l).all(|j| i == j || a[(i, j)] == 0.) {
                scale[l - 1] = i as f64;
                if i != l - 1 {
                    exchange(a, i, l - 1, k, l);
                }
                found = true;
                if l == 1 {
                    return (0, 1, scale);
                }
                l -= 1;
            }
        }
    }
    found = true;
    while found {
        found = false;
        let first = k;
        for j in first..l {
            if (k..l).all(|i| i == j || a[(i, j)] == 0.) {
                scale[k] = j as f64;
                if j != k {
                    exchange(a, j, k, k, l);
                }
                found = true;
                k += 1;
            }
        }
    }
    scale[k..l].fill(1.);
    let sfmin1 = f64::MIN_POSITIVE / f64::EPSILON;
    let sfmax1 = 1. / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1. / sfmin2;
    let mut column = vec![0.; n];
    let mut changed = true;
    while changed {
        changed = false;
        for i in k..l {
            for (r, c) in column[..l].iter_mut().enumerate() {
                *c = a[(r, i)];
            }
            let mut c = nrm2(&column[k..l]);
            let mut r = nrm2(&a.row(i)[k..l]);
            let mut ca = column[..l].iter().fold(0., |m: f64, v| m.max(v.abs()));
            let mut ra = a.row(i)[k..].iter().fold(0., |m: f64, v| m.max(v.abs()));
            if c == 0. || r == 0. {
                continue;
            }
            let mut g = r / SCLFAC;
            let mut f = 1f64;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f /= SCLFAC;
                c /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                r *= SCLFAC;
                ra *= SCLFAC;
            }
            if c + r >= FACTOR * s || (f < 1. && scale[i] < 1. && f * scale[i] <= sfmin1) || (f > 1. && scale[i] > 1. && scale[i] >= sfmax1 / f) {
                continue;
            }
            scale[i] *= f;
            changed = true;
            scal(1. / f, &mut a.row_mut(i)[k..]);
            for row in 0..l {
                a[(row, i)] *= f;
            }
        }
    }
    (k, l, scale)
}

fn balance_back(ilo: usize, ihi: usize, scale: &[f64], v: &mut [f64]) {
    let n = scale.len();
    let scale_row = |v: &mut [f64], i: usize, s: f64| v.iter_mut().skip(i).step_by(n).for_each(|x| *x *= s);
    let swap_rows = |v: &mut [f64], i: usize, j: usize| (0..n).for_each(|c| v.swap(c * n + i, c * n + j));
    if ihi - ilo > 1 {
        for (i, &s) in scale.iter().enumerate().take(ihi).skip(ilo) {
            scale_row(v, i, s);
        }
    }
    for i in (0..ilo).rev().chain(ihi..n) {
        let partner = scale[i] as usize;
        if partner != i {
            swap_rows(v, i, partner);
        }
    }
}

fn eig_impl(a: &Mat, vectors: bool) -> Result<(Vec<Complex64>, Option<CMat>), LinAlgError> {
    let n = a.rows();
    if a.cols() != n {
        return Err(LinAlgError::Shape);
    }
    if !a.is_finite() {
        return Err(LinAlgError::NonFinite);
    }
    if n == 0 {
        return Ok((Vec::new(), vectors.then(|| CMat { rows: 0, cols: 0, data: Vec::new() })));
    }
    let mut work = a.clone();
    let anrm = work.as_slice().iter().fold(0., |m: f64, v| m.max(v.abs()));
    let smlnum = f64::MIN_POSITIVE.sqrt() / f64::EPSILON;
    let bignum = 1. / smlnum;
    let rescale = if anrm > 0. && anrm < smlnum {
        Some(smlnum / anrm)
    } else if anrm > bignum {
        Some(bignum / anrm)
    } else {
        None
    };
    if let Some(factor) = rescale {
        work.scale(factor);
    }
    let (ilo, ihi, scale) = balance(&mut work);
    let (mut re, mut im) = (vec![0.; n], vec![0.; n]);
    let mut v = if vectors { vec![0.; n * n] } else { Vec::new() };
    let compute = if vectors { ComputeEigenvectors::Yes } else { ComputeEigenvectors::No };
    let mut config = <fevd::EvdParams as Auto<f64>>::auto();
    config.schur.blocking_threshold = 76;
    let params = Spec::new(config);
    let mut buf = scratch(fevd::evd_scratch::<f64>(n, ComputeEigenvectors::No, compute, Par::Seq, params), n);
    fevd::evd_real(
        MatRef::from_row_major_slice(work.as_slice(), n, n),
        DiagMut::from_slice_mut(&mut re),
        DiagMut::from_slice_mut(&mut im),
        None,
        vectors.then(|| MatMut::from_column_major_slice_mut(&mut v, n, n)),
        Par::Seq,
        MemStack::new(&mut buf),
        params,
    )
    .map_err(|_| LinAlgError::NotConverged)?;
    if let Some(factor) = rescale {
        scal(1. / factor, &mut re);
        scal(1. / factor, &mut im);
    }
    let vecs = if vectors {
        balance_back(ilo, ihi, &scale, &mut v);
        normalize_geev(n, &im, &mut v);
        Some(unpack_eigenvectors(n, &mut re, &mut im, &mut v))
    } else {
        order_conjugate_pairs(&mut re, &mut im);
        None
    };
    let w = re.iter().zip(&im).map(|(&x, &y)| Complex64::new(x, y)).collect();
    Ok((w, vecs))
}

fn order_conjugate_pairs(re: &mut [f64], im: &mut [f64]) {
    let mut j = 0;
    while j < re.len() {
        if im[j] == 0. {
            j += 1;
        } else {
            if im[j] < 0. && j + 1 < re.len() {
                im.swap(j, j + 1);
                re.swap(j, j + 1);
            }
            j += 2;
        }
    }
}

pub fn eig(a: &Mat) -> Result<(Vec<Complex64>, CMat), LinAlgError> {
    let (w, v) = eig_impl(a, true)?;
    Ok((w, v.expect("eigenvectors were requested")))
}

pub fn eigvals(a: &Mat) -> Result<Vec<Complex64>, LinAlgError> {
    Ok(eig_impl(a, false)?.0)
}

pub fn eig_generalized(a: &Mat, b: &Mat) -> Result<(Vec<Complex64>, CMat), LinAlgError> {
    let n = a.rows();
    if a.cols() != n || b.shape() != (n, n) {
        return Err(LinAlgError::Shape);
    }
    if !a.is_finite() || !b.is_finite() {
        return Err(LinAlgError::NonFinite);
    }
    if n == 0 {
        return Ok((Vec::new(), CMat { rows: 0, cols: 0, data: Vec::new() }));
    }
    let (mut ac, mut bc) = (ColMat::from_mat(a), ColMat::from_mat(b));
    let (mut re, mut im, mut beta) = (vec![0.; n], vec![0.; n], vec![0.; n]);
    let mut v = vec![0.; n * n];
    let mut buf = scratch(fgevd::gevd_scratch::<f64>(n, ComputeEigenvectors::No, ComputeEigenvectors::Yes, Par::Seq, Default::default()), n);
    fgevd::gevd_real(
        MatMut::from_column_major_slice_mut(&mut ac.data, n, n),
        MatMut::from_column_major_slice_mut(&mut bc.data, n, n),
        DiagMut::from_slice_mut(&mut re),
        DiagMut::from_slice_mut(&mut im),
        DiagMut::from_slice_mut(&mut beta),
        None,
        Some(MatMut::from_column_major_slice_mut(&mut v, n, n)),
        Par::Seq,
        MemStack::new(&mut buf),
        Default::default(),
    )
    .map_err(|_| LinAlgError::NotConverged)?;
    let mut j = 0;
    while j < n {
        if im[j] == 0. {
            let col = &mut v[j * n..(j + 1) * n];
            let scl = 1. / nrm2(col);
            scal(scl, col);
            j += 1;
        } else {
            let pair = &mut v[j * n..(j + 2) * n];
            let scl = 1. / nrm2(pair);
            scal(scl, pair);
            j += 2;
        }
    }
    let ratio = |re: f64, im: f64, beta: f64| {
        if beta != 0. {
            Complex64::new(re, im) / beta
        } else if re != 0. || im != 0. {
            Complex64::new(f64::INFINITY, 0.)
        } else {
            Complex64::new(f64::NAN, 0.)
        }
    };
    let mut j = 0;
    while j < n {
        if im[j] == 0. || j + 1 == n {
            (re[j], im[j]) = (ratio(re[j], 0., beta[j]).re, 0.);
            j += 1;
        } else {
            let w = ratio(re[j], im[j], beta[j]);
            (re[j], im[j]) = (w.re, w.im);
            (re[j + 1], im[j + 1]) = (w.re, -w.im);
            j += 2;
        }
    }
    let vecs = unpack_eigenvectors(n, &mut re, &mut im, &mut v);
    let w = re.iter().zip(&im).map(|(&x, &y)| Complex64::new(x, y)).collect();
    Ok((w, vecs))
}
