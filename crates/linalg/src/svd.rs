use crate::buffer::Buffer;
use crate::error::LinAlgError;
use crate::kernels::{ColMat, fused, scratch, transpose_into};
use crate::mat::Mat;
use crate::qr::Reflectors;
use faer::diag::DiagMut;
use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch, apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::matmul::matmul as gemm;
use faer::linalg::matmul::triangular::{self, BlockStructure};
use faer::linalg::qr::no_pivoting::factor::recommended_block_size;
use faer::linalg::svd::bidiag::{BidiagParams, bidiag_in_place, bidiag_in_place_scratch};
use faer::linalg::svd::{self as fsvd, ComputeSvdVectors, SvdParams};
use faer::{Accum, Auto, Conj, MatMut, MatRef, Par, Spec};

const BLOCKED_Q_MIN_WORK: usize = 1 << 16;
const NEWTON_MIN_ORDER: usize = 128;

const DIVIDE_MIN_ORDER: usize = 128;

#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_SVD_MIN_WORK: usize = 100_000;

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_route(m: usize, n: usize) -> bool {
    let k = m.min(n);
    k >= 16 && m * n * k >= SYSTEM_SVD_MIN_WORK && crate::backend::system()
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_svd(a: &Mat, full: bool) -> Result<Svd, LinAlgError> {
    use crate::accelerate::{SingularVectors, dgesdd};
    let (m, n) = a.shape();
    let k = m.min(n);
    let (uc, vc, mode) = if full { (m, n, SingularVectors::Full) } else { (k, k, SingularVectors::Thin) };
    let mut a_cm = Buffer::stale(m * n);
    transpose_into(a.as_slice(), m, n, &mut a_cm);
    let (mut s, mut u_cm, mut vt_cm) = (vec![0.; k], Buffer::stale(m * uc), Buffer::stale(vc * n));
    if !dgesdd(mode, m, n, &mut a_cm, &mut s, &mut u_cm, &mut vt_cm) {
        return Err(LinAlgError::NotConverged);
    }
    let (mut u, mut vt) = (vec![0.; m * uc], vec![0.; vc * n]);
    transpose_into(&u_cm, uc, m, &mut u);
    transpose_into(&vt_cm, n, vc, &mut vt);
    Ok(Svd { u: Mat::from_vec(m, uc, u), s, vt: Mat::from_vec(vc, n, vt) })
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_svdvals(a: &Mat) -> Result<Vec<f64>, LinAlgError> {
    let (m, n) = a.shape();
    let mut a_cm = Buffer::stale(m * n);
    transpose_into(a.as_slice(), m, n, &mut a_cm);
    let mut s = vec![0.; m.min(n)];
    let converged = crate::accelerate::dgesdd(crate::accelerate::SingularVectors::None, m, n, &mut a_cm, &mut s, &mut [], &mut []);
    if converged { Ok(s) } else { Err(LinAlgError::NotConverged) }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    pub u: Mat,
    pub s: Vec<f64>,
    pub vt: Mat,
}

pub(crate) fn svd_colmajor(a: MatRef<'_, f64>, s: &mut [f64], u: Option<(&mut [f64], usize)>, v: Option<(&mut [f64], usize)>) -> Result<(), LinAlgError> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    debug_assert_eq!(s.len(), k);
    if k == 0 {
        return Ok(());
    }
    if k < DIVIDE_MIN_ORDER {
        return if m >= n { small_svd(a, s, u, v) } else { small_svd(a.transpose(), s, v, u) };
    }
    let mode = |cols: usize, full: usize| {
        if cols == full && full != k { ComputeSvdVectors::Full } else { ComputeSvdVectors::Thin }
    };
    let cu = u.as_ref().map_or(ComputeSvdVectors::No, |&(_, c)| mode(c, m));
    let cv = v.as_ref().map_or(ComputeSvdVectors::No, |&(_, c)| mode(c, n));
    let params = Spec::new(SvdParams { qr_ratio_threshold: f64::INFINITY, ..<SvdParams as Auto<f64>>::auto() });
    let mut buf = scratch(fsvd::svd_scratch::<f64>(m, n, cu, cv, Par::Seq, params), m.max(n));
    fsvd::svd(
        a,
        DiagMut::from_slice_mut(s),
        u.map(|(data, cols)| MatMut::from_column_major_slice_mut(data, m, cols)),
        v.map(|(data, cols)| MatMut::from_column_major_slice_mut(data, n, cols)),
        Par::Seq,
        MemStack::new(&mut buf),
        params,
    )
    .map_err(|_| LinAlgError::NotConverged)
}

fn small_svd(a: MatRef<'_, f64>, s: &mut [f64], u: Option<(&mut [f64], usize)>, v: Option<(&mut [f64], usize)>) -> Result<(), LinAlgError> {
    let (m, n) = (a.nrows(), a.ncols());
    let block = recommended_block_size::<f64>(m, n);
    let (mut bid, mut left, mut right) = (Buffer::stale(m * n), Buffer::stale(block * n), Buffer::stale(block * (n - 1)));
    MatMut::from_column_major_slice_mut(&mut bid, m, n).copy_from(a);
    let params = Spec::new(<BidiagParams as Auto<f64>>::auto());
    let widest = u.as_ref().map_or(0, |u| u.1).max(n);
    let mut memory = scratch(
        StackReq::any_of(&[
            bidiag_in_place_scratch::<f64>(m, n, Par::Seq, params),
            apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(m, block, widest),
        ]),
        m,
    );
    bidiag_in_place(
        MatMut::from_column_major_slice_mut(&mut bid, m, n),
        MatMut::from_column_major_slice_mut(&mut left, block, n),
        MatMut::from_column_major_slice_mut(&mut right, block, n - 1),
        Par::Seq,
        MemStack::new(&mut memory),
        params,
    );
    let mut off = [0f64; DIVIDE_MIN_ORDER];
    let off = &mut off[..n];
    for j in 0..n {
        s[j] = bid[j * m + j];
        off[j] = if j + 1 < n { bid[(j + 1) * m + j] } else { 0. };
    }
    if !s.iter().chain(off.iter()).all(|v| v.is_finite()) {
        return Err(LinAlgError::NotConverged);
    }
    let identity = |x: &mut [f64], rows: usize| {
        x.fill(0.);
        x.chunks_exact_mut(rows).enumerate().for_each(|(j, column)| column[j] = 1.);
    };
    let (mut u, mut v) = (u, v);
    if let Some((u, _)) = &mut u {
        identity(u, m);
    }
    if let Some((v, _)) = &mut v {
        identity(v, n);
    }
    let turned_left = u.as_mut().map(|(u, _)| Columns { data: u, stride: m, rows: n });
    let turned_right = v.as_mut().map(|(v, _)| Columns { data: v, stride: n, rows: n });
    if !bidiagonal_qr(s, off, turned_right, turned_left) {
        return Err(LinAlgError::NotConverged);
    }
    if let Some((u, cols)) = u {
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            MatRef::from_column_major_slice(&bid, m, n),
            MatRef::from_column_major_slice(&left, block, n),
            Conj::No,
            MatMut::from_column_major_slice_mut(u, m, cols),
            Par::Seq,
            MemStack::new(&mut memory),
        );
    }
    if let Some((v, cols)) = v {
        for j in 1..n {
            for i in 0..j {
                bid[i * m + j] = bid[j * m + i];
            }
        }
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            MatRef::from_column_major_slice(&bid, m, n).submatrix(1, 0, n - 1, n - 1),
            MatRef::from_column_major_slice(&right, block, n - 1),
            Conj::Yes,
            MatMut::from_column_major_slice_mut(v, n, cols).subrows_mut(1, n - 1),
            Par::Seq,
            MemStack::new(&mut memory),
        );
    }
    Ok(())
}

struct Columns<'a> {
    data: &'a mut [f64],
    stride: usize,
    rows: usize,
}

impl Columns<'_> {
    fn pair(&mut self, i: usize, j: usize) -> (&mut [f64], &mut [f64]) {
        debug_assert!(i < j);
        let (head, tail) = self.data.split_at_mut(j * self.stride);
        (&mut head[i * self.stride..][..self.rows], &mut tail[..self.rows])
    }

    fn rotate(&mut self, i: usize, j: usize, (c, s): (f64, f64)) {
        if c == 1. && s == 0. {
            return;
        }
        let (x, y) = self.pair(i, j);
        for (x, y) in x.iter_mut().zip(y) {
            (*x, *y) = (fused(-s, *y, *x * c), fused(s, *x, *y * c));
        }
    }

    fn sweep(&mut self, first: usize, turns: &[(f64, f64)]) {
        let mut row = 0;
        while row + 8 <= self.rows {
            self.sweep_rows::<8>(first, row, turns);
            row += 8;
        }
        if row + 4 <= self.rows {
            self.sweep_rows::<4>(first, row, turns);
            row += 4;
        }
        while row < self.rows {
            self.sweep_rows::<1>(first, row, turns);
            row += 1;
        }
    }

    #[inline(always)]
    fn sweep_rows<const W: usize>(&mut self, first: usize, row: usize, turns: &[(f64, f64)]) {
        let whole = "the rows lie inside the column";
        let mut columns = self.data.chunks_mut(self.stride).skip(first).map(|column| column[row..].first_chunk_mut::<W>().expect(whole));
        let mut slot = columns.next().expect("one column more than rotations");
        let mut carried = *slot;
        for (&(c, s), next) in turns.iter().zip(columns) {
            let entries = *next;
            if c == 1. && s == 0. {
                *slot = carried;
                carried = entries;
            } else {
                *slot = std::array::from_fn(|l| fused(-s, entries[l], carried[l] * c));
                carried = std::array::from_fn(|l| fused(s, carried[l], entries[l] * c));
            }
            slot = next;
        }
        *slot = carried;
    }
}

#[inline]
fn givens(p: f64, q: f64) -> (f64, f64) {
    if q == 0. {
        return (if p < 0. { -1. } else { 1. }, 0.);
    }
    if p == 0. {
        return (0., if q < 0. { 1. } else { -1. });
    }
    if p.abs() > q.abs() {
        let t = q / p;
        let u = (t * t + 1.).sqrt();
        let c = 1. / if p < 0. { -u } else { u };
        (c, -t * c)
    } else {
        let t = p / q;
        let u = (t * t + 1.).sqrt();
        let s = -(1. / if q < 0. { -u } else { u });
        (-t * s, s)
    }
}

fn bidiagonal_qr<'a>(d: &mut [f64], e: &mut [f64], mut v: Option<Columns<'a>>, mut u: Option<Columns<'a>>) -> bool {
    const EPS2: f64 = f64::EPSILON * f64::EPSILON;
    const TINY: f64 = f64::MIN_POSITIVE;
    let n = d.len();
    let largest = d.iter().chain(e.iter()).fold(0f64, |peak, x| peak.max(x.abs()));
    if largest == 0. {
        return true;
    }
    let shrink = 1. / largest;
    d.iter_mut().chain(e.iter_mut()).for_each(|x| *x *= shrink);
    let mut turns = [[(0f64, 0f64); DIVIDE_MIN_ORDER]; 2];
    let mut settled = false;
    for _ in 0..32 * n * n {
        for i in 0..n - 1 {
            if e[i] * e[i] <= EPS2 * (d[i] * d[i + 1]).abs() + TINY {
                e[i] = 0.;
            }
        }
        let mut end = n;
        while end >= 2 && e[end - 2] * e[end - 2] <= TINY {
            end -= 1;
        }
        if end == 1 {
            settled = true;
            break;
        }
        let mut start = end - 1;
        while start >= 1 && e[start - 1] != 0. {
            start -= 1;
        }
        let mut split = false;
        for i in start..end - 1 {
            if d[i].abs() <= f64::EPSILON {
                split = true;
                let mut bulge = e[i];
                e[i] = 0.;
                for j in i + 1..end {
                    let (c, s) = givens(d[j], bulge);
                    d[j] = c * d[j] - s * bulge;
                    if j + 1 < end {
                        bulge = s * e[j];
                        e[j] *= c;
                    }
                    if let Some(u) = &mut u {
                        u.rotate(i, j, (c, -s));
                    }
                }
            }
        }
        if split {
            continue;
        }
        let (last, before) = (end - 1, end - 2);
        let t00 = if end - start == 2 { d[before] * d[before] } else { d[before] * d[before] + e[end - 3] * e[end - 3] };
        let t11 = d[last] * d[last] + e[before] * e[before];
        let t01 = d[before] * e[before];
        let t01 = t01 * t01;
        let shift = if t01 > TINY {
            let half = (t00 - t11) * 0.5;
            let root = (half * half + t01).sqrt();
            t11 - t01 / (half + if half < 0. { -root } else { root })
        } else {
            t11
        };
        let mut y = d[start] * d[start] - shift;
        let mut z = d[start] * e[start];
        for k in start..last {
            let (c, s) = givens(y, z);
            if k > start {
                e[k - 1] = (c * y - s * z).abs();
            }
            (y, e[k]) = (c * d[k] - s * e[k], s * d[k] + c * e[k]);
            z = -s * d[k + 1];
            d[k + 1] *= c;
            turns[0][k] = (c, s);
            let (c, s) = givens(y, z);
            d[k] = c * y - s * z;
            (e[k], d[k + 1]) = (c * e[k] - s * d[k + 1], s * e[k] + c * d[k + 1]);
            if k + 1 < last {
                y = e[k];
                z = -s * e[k + 1];
                e[k + 1] *= c;
            }
            turns[1][k] = (c, s);
        }
        for (x, turns) in [&mut v, &mut u].into_iter().zip(&turns) {
            if let Some(x) = x {
                x.sweep(start, &turns[start..last]);
            }
        }
    }
    if !settled {
        return false;
    }
    for (j, value) in d.iter_mut().enumerate() {
        if *value < 0. {
            *value = -*value;
            if let Some(u) = &mut u {
                u.data[j * u.stride..][..u.rows].iter_mut().for_each(|x| *x = -*x);
            }
        }
    }
    for k in 0..n {
        let (mut at, mut peak) = (k, 0.);
        for (j, &value) in d.iter().enumerate().skip(k) {
            if value > peak {
                (at, peak) = (j, value);
            }
        }
        if at != k {
            d.swap(k, at);
            for x in [&mut u, &mut v].into_iter().flatten() {
                let (a, b) = x.pair(k, at);
                a.swap_with_slice(b);
            }
        }
    }
    d.iter_mut().for_each(|x| *x *= largest);
    true
}

#[inline]
fn two_sum(sum: f64, term: f64) -> (f64, f64) {
    let next = sum + term;
    let added = next - sum;
    (next, (sum - (next - added)) + (term - added))
}

fn sum_of_squares(x: &[f64]) -> f64 {
    let (mut sums, mut carries) = ([0f64; 4], [0f64; 4]);
    let (quads, tail) = x.as_chunks::<4>();
    for quad in quads {
        for lane in 0..4 {
            let (next, error) = two_sum(sums[lane], quad[lane] * quad[lane]);
            sums[lane] = next;
            carries[lane] += error;
        }
    }
    let (mut sum, mut carry) = (0f64, carries.iter().sum::<f64>());
    for term in sums.into_iter().chain(tail.iter().map(|v| v * v)) {
        let (next, error) = two_sum(sum, term);
        sum = next;
        carry += error;
    }
    sum + carry
}

fn normalize_columns(x: &mut [f64], rows: usize) {
    for column in x.chunks_exact_mut(rows) {
        let norm = sum_of_squares(column).sqrt();
        if norm > 0. && norm.is_finite() {
            column.iter_mut().for_each(|v| *v /= norm);
        }
    }
}

fn orthonormalize(x: &mut [f64], rows: usize, cols: usize, newton: bool) {
    if !newton || cols < NEWTON_MIN_ORDER {
        return normalize_columns(x, rows);
    }
    let copy = x.to_vec();
    let basis = MatRef::from_column_major_slice(&copy, rows, cols);
    let mut defect = vec![0.; cols * cols];
    triangular::matmul(
        MatMut::from_column_major_slice_mut(&mut defect, cols, cols),
        BlockStructure::TriangularLower,
        Accum::Replace,
        basis.transpose(),
        BlockStructure::Rectangular,
        basis,
        BlockStructure::Rectangular,
        1.,
        Par::Seq,
    );
    for j in 0..cols {
        defect[j * cols + j] -= 1.;
        for i in j + 1..cols {
            defect[i * cols + j] = defect[j * cols + i];
        }
    }
    gemm(MatMut::from_column_major_slice_mut(x, rows, cols), Accum::Add, basis, MatRef::from_column_major_slice(&defect, cols, cols), -0.5, Par::Seq);
    normalize_columns(x, rows);
}

fn reduces_first(long: usize, short: usize) -> bool {
    6 * long > 11 * short
}

fn svd_reduced(x: ColMat, full: bool, newton: bool) -> Result<(ColMat, Vec<f64>, Vec<f64>), LinAlgError> {
    let (m, n) = (x.m, x.n);
    let qr = Reflectors::new(x);
    let r = qr.r(n);
    let mut s = vec![0.; n];
    let (mut u_r, mut v) = (vec![0.; n * n], vec![0.; n * n]);
    svd_colmajor(MatRef::from_row_major_slice(r.as_slice(), n, n), &mut s, Some((&mut u_r, n)), Some((&mut v, n)))?;
    orthonormalize(&mut u_r, n, n, newton);
    orthonormalize(&mut v, n, n, newton);
    let mut u = ColMat::zeros(m, if full { m } else { n });
    for (dst, src) in u.data.chunks_exact_mut(m).zip(u_r.chunks_exact(n)) {
        dst[..n].copy_from_slice(src);
    }
    for j in n..u.n {
        u.data[j * m + j] = 1.;
    }
    if m * u.n * n >= BLOCKED_Q_MIN_WORK {
        qr.apply_q_blocked(&mut u);
    } else {
        qr.apply_columns(&mut u, false);
    }
    normalize_columns(&mut u.data, m);
    Ok((u, s, v))
}

fn svd_impl(a: &Mat, full: bool, newton: bool) -> Result<Svd, LinAlgError> {
    let (m, n) = a.shape();
    let k = m.min(n);
    let (uc, vc) = if full { (m, n) } else { (k, k) };
    if k == 0 {
        let u = if full { Mat::identity(m) } else { Mat::zeros(m, 0) };
        let vt = if full { Mat::identity(n) } else { Mat::zeros(0, n) };
        return Ok(Svd { u, s: Vec::new(), vt });
    }
    if !a.is_finite() {
        return Err(LinAlgError::NotConverged);
    }
    system_blas! {
        if system_route(m, n) {
            return system_svd(a, full);
        }
    }
    if reduces_first(m, n) {
        let (u, s, v) = svd_reduced(ColMat::from_mat(a), full, newton)?;
        return Ok(Svd { u: u.to_mat(), s, vt: Mat::from_vec(n, n, v) });
    }
    if reduces_first(n, m) {
        let (u_t, s, v_t) = svd_reduced(ColMat::from_mat_transposed(a), full, newton)?;
        let mut u = vec![0.; m * m];
        transpose_into(&v_t, m, m, &mut u);
        return Ok(Svd { u: Mat::from_vec(m, m, u), s, vt: Mat::from_vec(vc, n, u_t.data.into_vec()) });
    }
    let mut s = vec![0.; k];
    let mut u_cm = Buffer::stale(m * uc);
    let mut vt = vec![0.; vc * n];
    svd_colmajor(MatRef::from_row_major_slice(a.as_slice(), m, n), &mut s, Some((&mut u_cm, uc)), Some((&mut vt, vc)))?;
    orthonormalize(&mut u_cm, m, uc, newton);
    orthonormalize(&mut vt, n, vc, newton);
    let mut u = vec![0.; m * uc];
    transpose_into(&u_cm, uc, m, &mut u);
    Ok(Svd { u: Mat::from_vec(m, uc, u), s, vt: Mat::from_vec(vc, n, vt) })
}

pub fn svd(a: &Mat) -> Result<Svd, LinAlgError> {
    svd_impl(a, false, true)
}

pub fn svd_full(a: &Mat) -> Result<Svd, LinAlgError> {
    svd_impl(a, true, true)
}

pub fn svdvals(a: &Mat) -> Result<Vec<f64>, LinAlgError> {
    let (m, n) = a.shape();
    let mut s = vec![0.; m.min(n)];
    if s.is_empty() {
        return Ok(s);
    }
    if !a.is_finite() {
        return Err(LinAlgError::NotConverged);
    }
    system_blas! {
        if system_route(m, n) {
            return system_svdvals(a);
        }
    }
    if reduces_first(m, n) || reduces_first(n, m) {
        let k = s.len();
        let long = if m > n { ColMat::from_mat(a) } else { ColMat::from_mat_transposed(a) };
        let r = Reflectors::new(long).r(k);
        svd_colmajor(MatRef::from_row_major_slice(r.as_slice(), k, k), &mut s, None, None)?;
        return Ok(s);
    }
    svd_colmajor(MatRef::from_row_major_slice(a.as_slice(), m, n), &mut s, None, None)?;
    Ok(s)
}

pub fn pinv(a: &Mat, rcond: Option<f64>) -> Result<Mat, LinAlgError> {
    let (m, n) = a.shape();
    if m == 0 || n == 0 {
        return Ok(Mat::zeros(n, m));
    }
    let Svd { u, mut s, vt } = svd_impl(a, false, false)?;
    let cutoff = rcond.unwrap_or(1e-15) * s[0];
    for v in &mut s {
        *v = if *v > cutoff { 1. / *v } else { 0. };
    }
    let mut w = u.t();
    for (l, &inv) in s.iter().enumerate() {
        w.row_mut(l).iter_mut().for_each(|x| *x *= inv);
    }
    Ok(vt.t_matmul(&w))
}

pub fn cond(a: &Mat) -> Result<f64, LinAlgError> {
    if a.rows() == 0 || a.cols() == 0 {
        return Err(LinAlgError::Shape);
    }
    if !a.is_finite() {
        let has_nan = a.as_slice().iter().any(|v| v.is_nan());
        return Ok(if has_nan { f64::NAN } else { f64::INFINITY });
    }
    let s = match svdvals(a) {
        Ok(s) => s,
        Err(_) => return Ok(f64::INFINITY),
    };
    let r = s[0] / s[s.len() - 1];
    Ok(if r.is_nan() { f64::INFINITY } else { r })
}

pub fn matrix_rank(a: &Mat, tol: Option<f64>) -> Result<usize, LinAlgError> {
    let s = svdvals(a)?;
    let tol = tol.unwrap_or_else(|| s.first().copied().unwrap_or(0.) * (a.rows().max(a.cols()) as f64 * f64::EPSILON));
    Ok(s.iter().filter(|&&v| v > tol).count())
}

fn numerical_rank(s: &[f64], shape: (usize, usize), rcond: Option<f64>) -> usize {
    let rcond = rcond.unwrap_or(f64::EPSILON * shape.0.max(shape.1) as f64);
    let tol = s.first().copied().unwrap_or(0.) * rcond;
    s.iter().filter(|&&v| v > tol).count()
}

pub fn null_space(a: &Mat, rcond: Option<f64>) -> Result<Mat, LinAlgError> {
    let Svd { s, vt, .. } = svd_full(a)?;
    let rank = numerical_rank(&s, a.shape(), rcond);
    Ok(vt.slice_rows(rank, a.cols()).t())
}

pub fn orth(a: &Mat, rcond: Option<f64>) -> Result<Mat, LinAlgError> {
    let Svd { u, s, .. } = svd(a)?;
    let rank = numerical_rank(&s, a.shape(), rcond);
    let keep: Vec<usize> = (0..rank).collect();
    Ok(u.select_cols(&keep))
}
