use crate::kernels::{
    ColMat, Deferred, GROUP, LAPACK_EPS, column_nrm2s, iamax, larfg, nrm2, reflect_all_columns, reflect_columns, scaled_products, transpose_into,
};
use crate::mat::{Mat, axpy, dot};
use faer::linalg::matmul::matmul as gemm;
use faer::{Accum, MatMut, MatRef, Par};

const BLOCK: usize = 32;
const BLOCKED_MIN: usize = 96;
const PIVOT_CROSSOVER: usize = 128;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_QR_MIN_WORK: usize = 1_000_000;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_PIVOTED_QR_MIN_WORK: usize = 1_500_000;

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn unpivoted_size(m: usize, n: usize, k: usize) -> bool {
    k >= 16 && m * n * k >= SYSTEM_QR_MIN_WORK
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn pivoted_size(m: usize, n: usize) -> bool {
    let work = m * n * m.min(n);
    work >= SYSTEM_PIVOTED_QR_MIN_WORK && (m >= 256 || work >= 2 * SYSTEM_PIVOTED_QR_MIN_WORK)
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_route(a: &ColMat, large: bool) -> bool {
    large && crate::backend::system() && crate::mat::all_finite(&a.data)
}

#[derive(Clone, Debug)]
pub(crate) struct Reflectors {
    pub a: ColMat,
    pub tau: Vec<f64>,
}

struct BlockReflector {
    rows: usize,
    jb: usize,
    v: Vec<f64>,
    t: Vec<f64>,
}

impl BlockReflector {
    fn new(a: &ColMat, tau: &[f64], j: usize, jb: usize) -> Self {
        let rows = a.m - j;
        let mut v = vec![0.; rows * jb];
        for (c, dst) in v.chunks_exact_mut(rows).enumerate() {
            dst[c] = 1.;
            dst[c + 1..].copy_from_slice(&a.col(j + c)[j + c + 1..]);
        }
        let mut t = vec![0.; jb * jb];
        for i in 0..jb {
            let ti = tau[j + i];
            if ti == 0. {
                continue;
            }
            let (done, column) = t.split_at_mut(i * jb);
            let vi = &v[i * rows + i..(i + 1) * rows];
            for l in 0..i {
                column[l] = -ti * dot(&v[l * rows + i..(l + 1) * rows], vi);
            }
            for l in 0..i {
                column[l] = (l..i).map(|p| done[p * jb + l] * column[p]).sum();
            }
            column[i] = ti;
        }
        Self { rows, jb, v, t }
    }

    fn apply(&self, mut c: MatMut<'_, f64>, transpose: bool, work: &mut Vec<f64>) {
        let (jb, nc) = (self.jb, c.ncols());
        work.clear();
        work.resize(jb * nc, 0.);
        let v = MatRef::from_column_major_slice(&self.v, self.rows, jb);
        gemm(MatMut::from_column_major_slice_mut(work, jb, nc), Accum::Replace, v.transpose(), c.as_ref(), 1., Par::Seq);
        let t = &self.t;
        for w in work.chunks_exact_mut(jb) {
            if transpose {
                for i in (0..jb).rev() {
                    w[i] = (0..=i).map(|l| t[i * jb + l] * w[l]).sum();
                }
            } else {
                for l in 0..jb {
                    w[l] = (l..jb).map(|p| t[p * jb + l] * w[p]).sum();
                }
            }
        }
        gemm(c.as_mut(), Accum::Add, v, MatRef::from_column_major_slice(work, jb, nc), -1., Par::Seq);
    }
}

struct Pivoting {
    a: ColMat,
    tau: Vec<f64>,
    perm: Vec<usize>,
    vn1: Vec<f64>,
    vn2: Vec<f64>,
}

struct PanelWork {
    f: Vec<f64>,
    row: Vec<f64>,
    suspect: Vec<usize>,
}

impl Pivoting {
    fn new(a: ColMat, norms: Vec<f64>) -> Self {
        let vn1 = norms;
        Self { tau: vec![0.; a.m.min(a.n)], perm: (0..a.n).collect(), vn2: vn1.clone(), vn1, a }
    }

    fn choose_pivot(&mut self, i: usize) -> usize {
        let pvt = i + iamax(&self.vn1[i..]);
        if pvt != i {
            self.perm.swap(i, pvt);
            self.vn1[pvt] = self.vn1[i];
            self.vn2[pvt] = self.vn2[i];
        }
        pvt
    }

    fn eliminate_panel(&mut self, offset: usize, nb: usize, work: &mut PanelWork) -> usize {
        let (m, n) = (self.a.m, self.a.n);
        let ns = n - offset;
        let tol3z = LAPACK_EPS.sqrt();
        let f = &mut work.f[..ns * nb];
        work.suspect.clear();
        let mut kb = 0;
        while kb < nb && work.suspect.is_empty() {
            let k = kb;
            let rk = offset + k;
            let pvt = self.choose_pivot(rk);
            if pvt != rk {
                self.a.swap_cols(rk, pvt);
                for l in 0..k {
                    f.swap(l * ns + pvt - offset, l * ns + k);
                }
            }
            let (before, at) = self.a.data.split_at_mut(rk * m);
            let (col, rest) = at.split_at_mut(m);
            let (f_done, f_rest) = f.split_at_mut(k * ns);
            let fk = &mut f_rest[..ns];
            let reflector = |l: usize| &before[(offset + l) * m + rk..(offset + l + 1) * m];
            for l in 0..k {
                axpy(-f_done[l * ns + k], reflector(l), &mut col[rk..]);
            }
            let (alpha, tail) = col[rk..].split_first_mut().expect("pivot row inside the matrix");
            let tau = larfg(alpha, tail);
            self.tau[rk] = tau;
            let akk = std::mem::replace(alpha, 1.);
            let v = &col[rk..];
            scaled_products(rest, m, rk, v, tau, &mut fk[k + 1..]);
            fk[..=k].fill(0.);
            for l in 0..k {
                axpy(-tau * dot(reflector(l), v), &f_done[l * ns..(l + 1) * ns], fk);
            }
            let row = &mut work.row[..ns - k - 1];
            for (dst, c) in row.iter_mut().zip(rest.chunks_exact(m)) {
                *dst = c[rk];
            }
            for l in 0..k {
                axpy(-before[(offset + l) * m + rk], &f_done[l * ns + k + 1..(l + 1) * ns], row);
            }
            axpy(-1., &fk[k + 1..], row);
            for (&src, c) in row.iter().zip(rest.chunks_exact_mut(m)) {
                c[rk] = src;
            }
            if rk + 1 < m.min(n) {
                for (j, &arj) in row.iter().enumerate() {
                    let c = rk + 1 + j;
                    if self.vn1[c] != 0. {
                        let ratio = arj.abs() / self.vn1[c];
                        let temp = ((1. + ratio) * (1. - ratio)).max(0.);
                        let q = self.vn1[c] / self.vn2[c];
                        if temp * (q * q) <= tol3z {
                            work.suspect.push(c);
                        } else {
                            self.vn1[c] *= temp.sqrt();
                        }
                    }
                }
            }
            col[rk] = akk;
            kb += 1;
        }
        let next = offset + kb;
        if kb < ns.min(m - offset) {
            let (left, right) = self.a.data.split_at_mut(next * m);
            let v = MatRef::from_column_major_slice(&left[offset * m..], m, kb).subrows(next, m - next);
            let ft = MatRef::from_column_major_slice(f, ns, nb).submatrix(kb, 0, ns - kb, kb).transpose();
            let trailing = MatMut::from_column_major_slice_mut(right, m, n - next).subrows_mut(next, m - next);
            gemm(trailing, Accum::Add, v, ft, -1., Par::Seq);
        }
        for &c in &work.suspect {
            self.vn1[c] = nrm2(&self.a.col(c)[next..]);
            self.vn2[c] = self.vn1[c];
        }
        kb
    }

    fn eliminate_unblocked(&mut self, start: usize) {
        let (m, n) = (self.a.m, self.a.n);
        let tol3z = LAPACK_EPS.sqrt();
        let mut updates = Deferred::new(n);
        for i in start..m.min(n) {
            let pvt = self.choose_pivot(i);
            self.tau[i] = updates.eliminate(&mut self.a.data, m, i, pvt, n);
            let (done, rest) = self.a.data.split_at_mut((i + 1) * m);
            let tail = &done[i * m + i + 1..];
            for (j, col) in (i + 1..n).zip(rest.chunks_exact_mut(m)) {
                if self.vn1[j] != 0. {
                    let ratio = col[i].abs() / self.vn1[j];
                    let temp = (1. - ratio * ratio).max(0.);
                    let q = self.vn1[j] / self.vn2[j];
                    if temp * (q * q) <= tol3z {
                        updates.settle(j, tail, &mut col[i + 1..]);
                        self.vn1[j] = nrm2(&col[i + 1..]);
                        self.vn2[j] = self.vn1[j];
                    } else {
                        self.vn1[j] *= temp.sqrt();
                    }
                }
            }
        }
    }
}

impl Reflectors {
    pub fn new(mut a: ColMat) -> Self {
        let (m, n) = (a.m, a.n);
        let k = m.min(n);
        let mut tau = vec![0.; k];
        system_blas! {
            if system_route(&a, unpivoted_size(m, n, k)) {
                crate::accelerate::dgeqrf(m, n, &mut a.data, &mut tau);
                return Self { a, tau };
            }
        }
        if k < BLOCKED_MIN {
            let mut updates = Deferred::new(n);
            for (i, t) in tau.iter_mut().enumerate() {
                *t = updates.eliminate(&mut a.data, m, i, i, n);
            }
            return Self { a, tau };
        }
        let mut work = Vec::new();
        for j in (0..k).step_by(BLOCK) {
            let jb = BLOCK.min(k - j);
            let mut updates = Deferred::new(j + jb);
            for (i, t) in tau.iter_mut().enumerate().skip(j).take(jb) {
                *t = updates.eliminate(&mut a.data, m, i, i, j + jb);
            }
            if j + jb < n {
                let block = BlockReflector::new(&a, &tau, j, jb);
                let trailing = MatMut::from_column_major_slice_mut(&mut a.data, m, n).submatrix_mut(j, j + jb, m - j, n - j - jb);
                block.apply(trailing, true, &mut work);
            }
        }
        Self { a, tau }
    }

    pub fn new_pivoted(a: ColMat) -> (Self, Vec<usize>) {
        Self::new_pivoted_from(a, None)
    }

    pub fn new_pivoted_from(a: ColMat, norms: Option<Vec<f64>>) -> (Self, Vec<usize>) {
        system_blas! {
            if system_route(&a, pivoted_size(a.m, a.n)) {
                let mut a = a;
                let (mut tau, mut perm) = (vec![0.; a.m.min(a.n)], vec![0; a.n]);
                crate::accelerate::dgeqp3(a.m, a.n, &mut a.data, &mut perm, &mut tau);
                return (Self { a, tau }, perm);
            }
        }
        let (n, k) = (a.n, a.m.min(a.n));
        let norms = norms.unwrap_or_else(|| if a.m > 0 { column_nrm2s(&a.data, a.m) } else { vec![0.; a.n] });
        let mut state = Pivoting::new(a, norms);
        let mut done = 0;
        if k > PIVOT_CROSSOVER {
            let top = k - PIVOT_CROSSOVER;
            let mut work = PanelWork { f: vec![0.; n * BLOCK], row: vec![0.; n], suspect: Vec::new() };
            while done < top {
                done += state.eliminate_panel(done, BLOCK.min(top - done), &mut work);
            }
        }
        state.eliminate_unblocked(done);
        (Self { a: state.a, tau: state.tau }, state.perm)
    }

    #[inline]
    pub fn m(&self) -> usize {
        self.a.m
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.tau.len()
    }

    pub fn r(&self, rows: usize) -> Mat {
        self.a.upper(rows)
    }

    pub fn q(&self, ncols: usize) -> Mat {
        let m = self.a.m;
        let k = self.k();
        debug_assert!(k <= ncols && ncols <= m);
        system_blas! {
            let reflectors = &self.a.data[..k * m];
            if unpivoted_size(m, ncols, k)
                && crate::backend::system()
                && crate::mat::all_finite(reflectors)
                && crate::mat::all_finite(&self.tau)
            {
                let mut q = ColMat::zeros(m, ncols);
                q.data[..k * m].copy_from_slice(reflectors);
                crate::accelerate::dorgqr(m, ncols, k, &mut q.data, &self.tau);
                return q.to_mat();
            }
        }
        let mut q = ColMat::zeros(m, ncols);
        if k >= BLOCKED_MIN {
            for j in 0..ncols {
                q.data[j * m + j] = 1.;
            }
            let mut work = Vec::new();
            for j in (0..k).step_by(BLOCK).rev() {
                let block = BlockReflector::new(&self.a, &self.tau, j, BLOCK.min(k - j));
                let target = MatMut::from_column_major_slice_mut(&mut q.data, m, ncols).submatrix_mut(j, j, m - j, ncols - j);
                block.apply(target, false, &mut work);
            }
            return q.to_mat();
        }
        for (at, group) in q.data.chunks_mut((GROUP * m).max(1)).enumerate() {
            let first = at * GROUP;
            let end = first + group.len() / m;
            for j in first.max(k)..end {
                group[(j - first) * m + j] = 1.;
            }
            for i in (first..end.min(k)).rev() {
                let tail = &self.a.col(i)[i + 1..];
                let tau = self.tau[i];
                let (head, rest) = group.split_at_mut((i + 1 - first) * m);
                if tau != 0. {
                    reflect_columns(tail, tau, rest, m, i);
                }
                let qi = &mut head[(i - first) * m..];
                qi[i] = 1. - tau;
                for (dst, &v) in qi[i + 1..].iter_mut().zip(tail) {
                    *dst = -tau * v;
                }
            }
            reflect_all_columns(&self.a.data, m, &self.tau[..first.min(k)], true, group);
        }
        q.to_mat()
    }

    pub fn apply_qt(&self, b: &mut [f64]) {
        debug_assert_eq!(b.len(), self.a.m);
        self.apply(b, true);
    }

    pub fn apply_q(&self, b: &mut [f64]) {
        debug_assert_eq!(b.len(), self.a.m);
        self.apply(b, false);
    }

    fn apply(&self, cols: &mut [f64], transpose: bool) {
        if !self.tau.is_empty() {
            reflect_all_columns(&self.a.data, self.a.m, &self.tau, !transpose, cols);
        }
    }

    pub fn apply_mat(&self, b: &mut Mat, transpose: bool) {
        let (m, w) = (self.a.m, b.cols());
        debug_assert_eq!(b.rows(), m);
        if m == 0 || w == 0 {
            return;
        }
        let mut c = ColMat::from_mat(b);
        self.apply_columns(&mut c, transpose);
        transpose_into(&c.data, w, m, b.as_mut_slice());
    }

    pub fn apply_columns(&self, c: &mut ColMat, transpose: bool) {
        debug_assert_eq!(c.m, self.a.m);
        self.apply(&mut c.data, transpose);
    }

    pub fn apply_q_blocked(&self, c: &mut ColMat) {
        let (m, k) = (self.a.m, self.k());
        debug_assert_eq!(c.m, m);
        if c.n == 0 {
            return;
        }
        let mut work = Vec::new();
        for j in (0..k).step_by(BLOCK).rev() {
            let block = BlockReflector::new(&self.a, &self.tau, j, BLOCK.min(k - j));
            let target = MatMut::from_column_major_slice_mut(&mut c.data, m, c.n).subrows_mut(j, m - j);
            block.apply(target, false, &mut work);
        }
    }
}

#[derive(Clone, Debug)]
pub struct QrFactor {
    reflectors: Reflectors,
    perm: Vec<usize>,
}

impl QrFactor {
    pub fn new(a: &Mat) -> Self {
        Self { reflectors: Reflectors::new(ColMat::from_mat(a)), perm: (0..a.cols()).collect() }
    }

    pub fn pivoted(a: &Mat) -> Self {
        let (reflectors, perm) = Reflectors::new_pivoted(ColMat::from_mat(a));
        Self { reflectors, perm }
    }

    pub fn pivoted_rows(a: &Mat) -> Self {
        let (reflectors, perm) = Reflectors::new_pivoted(ColMat::from_mat_transposed(a));
        Self { reflectors, perm }
    }

    pub fn truncate(&mut self, k: usize) {
        self.reflectors.tau.truncate(k);
    }

    pub fn rows(&self) -> usize {
        self.reflectors.a.m
    }

    pub fn cols(&self) -> usize {
        self.reflectors.a.n
    }

    pub fn k(&self) -> usize {
        self.reflectors.k()
    }

    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    pub fn r_col(&self, j: usize) -> &[f64] {
        &self.reflectors.a.col(j)[..self.rows().min(j + 1)]
    }

    pub fn r(&self) -> Mat {
        self.reflectors.r(self.k())
    }

    pub fn r_complete(&self) -> Mat {
        self.reflectors.r(self.rows())
    }

    pub fn q(&self) -> Mat {
        self.reflectors.q(self.k())
    }

    pub fn q_complete(&self) -> Mat {
        self.reflectors.q(self.rows())
    }

    pub fn apply_qt(&self, b: &mut [f64]) {
        assert_eq!(b.len(), self.rows(), "Q^T acts on vectors with one entry per row");
        self.reflectors.apply_qt(b);
    }

    pub fn apply_q(&self, b: &mut [f64]) {
        assert_eq!(b.len(), self.rows(), "Q acts on vectors with one entry per row");
        self.reflectors.apply_q(b);
    }

    pub fn apply_qt_rows(&self, b: &mut Mat) {
        assert_eq!(b.cols(), self.rows(), "Q^T acts on vectors with one entry per row");
        self.reflectors.apply(b.as_mut_slice(), true);
    }

    pub fn apply_q_rows(&self, b: &mut Mat) {
        assert_eq!(b.cols(), self.rows(), "Q acts on vectors with one entry per row");
        self.reflectors.apply(b.as_mut_slice(), false);
    }

    pub fn apply_qt_mat(&self, b: &mut Mat) {
        assert_eq!(b.rows(), self.rows(), "Q^T acts on matrices with the same number of rows");
        self.reflectors.apply_mat(b, true);
    }

    pub fn apply_q_mat(&self, b: &mut Mat) {
        assert_eq!(b.rows(), self.rows(), "Q acts on matrices with the same number of rows");
        self.reflectors.apply_mat(b, false);
    }
}

pub fn qr(a: &Mat) -> (Mat, Mat) {
    let f = Reflectors::new(ColMat::from_mat(a));
    let k = f.k();
    (f.q(k), f.r(k))
}

pub fn qr_complete(a: &Mat) -> (Mat, Mat) {
    let f = Reflectors::new(ColMat::from_mat(a));
    let m = f.m();
    (f.q(m), f.r(m))
}

pub fn qr_r(a: &Mat) -> Mat {
    let f = Reflectors::new(ColMat::from_mat(a));
    f.r(f.k())
}

pub fn qr_pivot(a: &Mat) -> (Mat, Mat, Vec<usize>) {
    let (f, perm) = Reflectors::new_pivoted(ColMat::from_mat(a));
    let k = f.k();
    (f.q(k), f.r(k), perm)
}

pub fn qr_pivot_complete(a: &Mat) -> (Mat, Mat, Vec<usize>) {
    let (f, perm) = Reflectors::new_pivoted(ColMat::from_mat(a));
    let m = f.m();
    (f.q(m), f.r(m), perm)
}

pub fn qr_pivot_r(a: &Mat) -> (Mat, Vec<usize>) {
    let (f, perm) = Reflectors::new_pivoted(ColMat::from_mat(a));
    (f.r(f.k()), perm)
}
