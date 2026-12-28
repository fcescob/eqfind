use crate::buffer::Buffer;
use faer::{MatMut, MatRef};
use std::cell::RefCell;
use std::ffi::{c_char, c_int};

const ROW_MAJOR: c_int = 101;
const COL_MAJOR: c_int = 102;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;
const UPPER: c_int = 121;
const LOWER: c_int = 122;

mod ffi {
    use std::ffi::{c_char, c_int};

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        #[link_name = "cblas_dgemm$NEWLAPACK"]
        pub fn cblas_dgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            b: *const f64,
            ldb: c_int,
            beta: f64,
            c: *mut f64,
            ldc: c_int,
        );
        #[link_name = "cblas_sgemm$NEWLAPACK"]
        pub fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
        #[link_name = "cblas_dsyrk$NEWLAPACK"]
        pub fn cblas_dsyrk(
            order: c_int,
            uplo: c_int,
            trans: c_int,
            n: c_int,
            k: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            beta: f64,
            c: *mut f64,
            ldc: c_int,
        );
        #[link_name = "cblas_dgemv$NEWLAPACK"]
        pub fn cblas_dgemv(
            order: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            x: *const f64,
            incx: c_int,
            beta: f64,
            y: *mut f64,
            incy: c_int,
        );
        #[link_name = "cblas_ddot$NEWLAPACK"]
        pub fn cblas_ddot(n: c_int, x: *const f64, incx: c_int, y: *const f64, incy: c_int) -> f64;
        #[link_name = "dgeqrf$NEWLAPACK"]
        pub fn dgeqrf(m: *const c_int, n: *const c_int, a: *mut f64, lda: *const c_int, tau: *mut f64, work: *mut f64, lwork: *const c_int, info: *mut c_int);
        #[link_name = "dorgqr$NEWLAPACK"]
        pub fn dorgqr(
            m: *const c_int,
            n: *const c_int,
            k: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            tau: *const f64,
            work: *mut f64,
            lwork: *const c_int,
            info: *mut c_int,
        );
        #[link_name = "dgeqp3$NEWLAPACK"]
        pub fn dgeqp3(
            m: *const c_int,
            n: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            jpvt: *mut c_int,
            tau: *mut f64,
            work: *mut f64,
            lwork: *const c_int,
            info: *mut c_int,
        );
        #[link_name = "dgesdd$NEWLAPACK"]
        pub fn dgesdd(
            jobz: *const c_char,
            m: *const c_int,
            n: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            s: *mut f64,
            u: *mut f64,
            ldu: *const c_int,
            vt: *mut f64,
            ldvt: *const c_int,
            work: *mut f64,
            lwork: *const c_int,
            iwork: *mut c_int,
            info: *mut c_int,
        );
        #[link_name = "dgelsd$NEWLAPACK"]
        pub fn dgelsd(
            m: *const c_int,
            n: *const c_int,
            nrhs: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            b: *mut f64,
            ldb: *const c_int,
            s: *mut f64,
            rcond: *const f64,
            rank: *mut c_int,
            work: *mut f64,
            lwork: *const c_int,
            iwork: *mut c_int,
            info: *mut c_int,
        );
        #[link_name = "dgelsy$NEWLAPACK"]
        pub fn dgelsy(
            m: *const c_int,
            n: *const c_int,
            nrhs: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            b: *mut f64,
            ldb: *const c_int,
            jpvt: *mut c_int,
            rcond: *const f64,
            rank: *mut c_int,
            work: *mut f64,
            lwork: *const c_int,
            info: *mut c_int,
        );
        #[link_name = "dgetrf$NEWLAPACK"]
        pub fn dgetrf(m: *const c_int, n: *const c_int, a: *mut f64, lda: *const c_int, ipiv: *mut c_int, info: *mut c_int);
        #[link_name = "dgesv$NEWLAPACK"]
        pub fn dgesv(n: *const c_int, nrhs: *const c_int, a: *mut f64, lda: *const c_int, ipiv: *mut c_int, b: *mut f64, ldb: *const c_int, info: *mut c_int);
        #[link_name = "dgetrs$NEWLAPACK"]
        pub fn dgetrs(
            trans: *const c_char,
            n: *const c_int,
            nrhs: *const c_int,
            a: *const f64,
            lda: *const c_int,
            ipiv: *const c_int,
            b: *mut f64,
            ldb: *const c_int,
            info: *mut c_int,
        );
        #[link_name = "dpotrf$NEWLAPACK"]
        pub fn dpotrf(uplo: *const c_char, n: *const c_int, a: *mut f64, lda: *const c_int, info: *mut c_int);
        #[link_name = "dpotrs$NEWLAPACK"]
        pub fn dpotrs(
            uplo: *const c_char,
            n: *const c_int,
            nrhs: *const c_int,
            a: *const f64,
            lda: *const c_int,
            b: *mut f64,
            ldb: *const c_int,
            info: *mut c_int,
        );
        #[link_name = "dsyevd$NEWLAPACK"]
        pub fn dsyevd(
            jobz: *const c_char,
            uplo: *const c_char,
            n: *const c_int,
            a: *mut f64,
            lda: *const c_int,
            w: *mut f64,
            work: *mut f64,
            lwork: *const c_int,
            iwork: *mut c_int,
            liwork: *const c_int,
            info: *mut c_int,
        );
        #[link_name = "dtrtrs$NEWLAPACK"]
        pub fn dtrtrs(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const c_int,
            nrhs: *const c_int,
            a: *const f64,
            lda: *const c_int,
            b: *mut f64,
            ldb: *const c_int,
            info: *mut c_int,
        );
    }
}

fn int(value: usize) -> c_int {
    c_int::try_from(value).expect("dimension beyond the 32-bit BLAS interface")
}

fn op(transposed: bool) -> c_int {
    if transposed { TRANS } else { NO_TRANS }
}

fn letter(value: u8) -> c_char {
    value as c_char
}

fn triangle(upper: bool) -> c_char {
    letter(if upper { b'U' } else { b'L' })
}

fn accepted(info: c_int, routine: &str) {
    assert!(info >= 0, "{routine} rejected argument {}", -info);
}

fn sizes(routine: &'static str, shape: [usize; 4], query: impl FnOnce() -> (f64, c_int)) -> (f64, c_int) {
    type Known = Option<(&'static str, [usize; 4], (f64, c_int))>;
    const SLOTS: usize = 64;
    thread_local! {
        static KNOWN: RefCell<[Known; SLOTS]> = const { RefCell::new([None; SLOTS]) };
    }
    let slot = shape.iter().fold(routine.len(), |hash, n| hash.wrapping_mul(31).wrapping_add(*n)) % SLOTS;
    KNOWN.with_borrow_mut(|known| match &known[slot] {
        Some((name, of, sizes)) if *name == routine && *of == shape => *sizes,
        _ => {
            let sizes = query();
            known[slot] = Some((routine, shape, sizes));
            sizes
        }
    })
}

fn workspace(size: f64) -> Buffer {
    Buffer::stale((size as usize).max(1))
}

pub(crate) fn dgemm(transpose_a: bool, m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n, "dgemm operands do not match {m}x{k}x{n}");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        return c.fill(0.);
    }
    let lda = if transpose_a { m } else { k };
    unsafe {
        ffi::cblas_dgemm(ROW_MAJOR, op(transpose_a), NO_TRANS, int(m), int(n), int(k), 1., a.as_ptr(), int(lda), b.as_ptr(), int(n), 0., c.as_mut_ptr(), int(n))
    }
}

fn layout(rows: usize, cols: usize, row_stride: isize, col_stride: isize) -> Option<(bool, usize)> {
    let leading = |stride: isize, least: usize| usize::try_from(stride).ok().filter(|&s| s >= least.max(1));
    if row_stride == 1
        && let Some(stride) = leading(col_stride, rows)
    {
        return Some((false, stride));
    }
    if col_stride == 1 { leading(row_stride, cols).map(|stride| (true, stride)) } else { None }
}

pub(crate) fn dgemm_views(dst: MatMut<'_, f64>, lhs: MatRef<'_, f64>, rhs: MatRef<'_, f64>, alpha: f64, beta: f64) -> bool {
    assert!(dst.nrows() == lhs.nrows() && dst.ncols() == rhs.ncols() && lhs.ncols() == rhs.nrows(), "dgemm operands do not match");
    let (dst, lhs, rhs) = if dst.row_stride() == 1 { (dst, lhs, rhs) } else { (dst.transpose_mut(), rhs.transpose(), lhs.transpose()) };
    let (m, n, k) = (dst.nrows(), dst.ncols(), lhs.ncols());
    let of = |x: MatRef<'_, f64>| layout(x.nrows(), x.ncols(), x.row_stride(), x.col_stride());
    let (Some((false, ldc)), Some((trans_a, lda)), Some((trans_b, ldb))) = (of(dst.as_ref()), of(lhs), of(rhs)) else { return false };
    if m == 0 || n == 0 || k == 0 {
        return false;
    }
    unsafe {
        ffi::cblas_dgemm(
            COL_MAJOR,
            op(trans_a),
            op(trans_b),
            int(m),
            int(n),
            int(k),
            alpha,
            lhs.as_ptr(),
            int(lda),
            rhs.as_ptr(),
            int(ldb),
            beta,
            dst.as_ptr_mut(),
            int(ldc),
        )
    }
    true
}

pub(crate) fn dsyrk_views(dst: MatMut<'_, f64>, b: MatRef<'_, f64>) -> bool {
    let (n, k) = (b.ncols(), b.nrows());
    assert!(dst.nrows() == n && dst.ncols() == n, "dsyrk operands do not match {k}x{n}");
    let (Some((by_rows, ldc)), Some((transposed, ldb))) = (layout(n, n, dst.row_stride(), dst.col_stride()), layout(k, n, b.row_stride(), b.col_stride()))
    else {
        return false;
    };
    if n == 0 || k == 0 {
        return false;
    }
    unsafe {
        ffi::cblas_dsyrk(
            COL_MAJOR,
            if by_rows { UPPER } else { LOWER },
            op(!transposed),
            int(n),
            int(k),
            1.,
            b.as_ptr(),
            int(ldb),
            0.,
            dst.as_ptr_mut(),
            int(ldc),
        )
    }
    true
}

pub(crate) fn sgemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() == m * k && b.len() == k * n && c.len() == m * n, "sgemm operands do not match {m}x{k}x{n}");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        return c.fill(0.);
    }
    unsafe { ffi::cblas_sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, int(m), int(n), int(k), 1., a.as_ptr(), int(k), b.as_ptr(), int(n), 0., c.as_mut_ptr(), int(n)) }
}

pub(crate) fn sgemm_add(m: usize, k: usize, a: &[f32], lda: usize, b: &[f32], c: &mut [f32], ldc: usize) {
    if m == 0 || k == 0 || b.is_empty() {
        return;
    }
    let n = b.len() / k;
    assert!(
        lda >= k && ldc >= n && a.len() >= (m - 1) * lda + k && b.len() == k * n && c.len() >= (m - 1) * ldc + n,
        "sgemm operands do not match {m}x{k} (rows {lda} apart) times {k}x{n} into {m}x{n} (rows {ldc} apart)"
    );
    unsafe {
        ffi::cblas_sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, int(m), int(n), int(k), 1., a.as_ptr(), int(lda), b.as_ptr(), int(n), 1., c.as_mut_ptr(), int(ldc))
    }
}

pub(crate) fn dsyrk_upper(m: usize, n: usize, a: &[f64], c: &mut [f64]) {
    assert!(a.len() == m * n && c.len() == n * n, "dsyrk operands do not match {m}x{n}");
    if n == 0 {
        return;
    }
    if m == 0 {
        return c.fill(0.);
    }
    unsafe { ffi::cblas_dsyrk(ROW_MAJOR, UPPER, TRANS, int(n), int(m), 1., a.as_ptr(), int(n), 0., c.as_mut_ptr(), int(n)) }
}

pub(crate) fn dgemv(transposed: bool, m: usize, n: usize, a: &[f64], x: &[f64], y: &mut [f64]) {
    let (read, written) = if transposed { (m, n) } else { (n, m) };
    assert!(a.len() == m * n && x.len() == read && y.len() == written, "dgemv operands do not match {m}x{n}");
    if m == 0 || n == 0 {
        return y.fill(0.);
    }
    unsafe { ffi::cblas_dgemv(ROW_MAJOR, op(transposed), int(m), int(n), 1., a.as_ptr(), int(n), x.as_ptr(), 1, 0., y.as_mut_ptr(), 1) }
}

pub(crate) fn ddot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "ddot operands differ in length");
    unsafe { ffi::cblas_ddot(int(x.len()), x.as_ptr(), 1, y.as_ptr(), 1) }
}

pub(crate) fn dgeqrf(m: usize, n: usize, a: &mut [f64], tau: &mut [f64]) {
    assert!(m > 0 && n > 0 && a.len() == m * n && tau.len() == m.min(n), "dgeqrf operands do not match {m}x{n}");
    let (rows, cols) = (int(m), int(n));
    let mut info = 0;
    let (size, _) = sizes("dgeqrf", [m, n, 0, 0], || {
        let mut size = 0.;
        unsafe { ffi::dgeqrf(&rows, &cols, a.as_mut_ptr(), &rows, tau.as_mut_ptr(), &mut size, &-1, &mut info) };
        accepted(info, "dgeqrf");
        (size, 0)
    });
    let mut work = workspace(size);
    let lwork = int(work.len());
    unsafe { ffi::dgeqrf(&rows, &cols, a.as_mut_ptr(), &rows, tau.as_mut_ptr(), work.as_mut_ptr(), &lwork, &mut info) };
    accepted(info, "dgeqrf");
}

pub(crate) fn dorgqr(m: usize, n: usize, k: usize, a: &mut [f64], tau: &[f64]) {
    assert!(n > 0 && k <= n && n <= m && a.len() == m * n && tau.len() == k, "dorgqr operands do not match {m}x{n}, {k}");
    let (rows, cols, reflectors) = (int(m), int(n), int(k));
    let mut info = 0;
    let (size, _) = sizes("dorgqr", [m, n, k, 0], || {
        let mut size = 0.;
        unsafe { ffi::dorgqr(&rows, &cols, &reflectors, a.as_mut_ptr(), &rows, tau.as_ptr(), &mut size, &-1, &mut info) };
        accepted(info, "dorgqr");
        (size, 0)
    });
    let mut work = workspace(size);
    let lwork = int(work.len());
    unsafe { ffi::dorgqr(&rows, &cols, &reflectors, a.as_mut_ptr(), &rows, tau.as_ptr(), work.as_mut_ptr(), &lwork, &mut info) };
    accepted(info, "dorgqr");
}

pub(crate) fn dgeqp3(m: usize, n: usize, a: &mut [f64], perm: &mut [usize], tau: &mut [f64]) {
    assert!(m > 0 && n > 0 && a.len() == m * n && perm.len() == n && tau.len() == m.min(n), "dgeqp3 operands do not match {m}x{n}");
    let (rows, cols) = (int(m), int(n));
    let mut jpvt: Vec<c_int> = vec![0; n];
    let mut info = 0;
    let (size, _) = sizes("dgeqp3", [m, n, 0, 0], || {
        let mut size = 0.;
        unsafe { ffi::dgeqp3(&rows, &cols, a.as_mut_ptr(), &rows, jpvt.as_mut_ptr(), tau.as_mut_ptr(), &mut size, &-1, &mut info) };
        accepted(info, "dgeqp3");
        (size, 0)
    });
    let mut work = workspace(size);
    let lwork = int(work.len());
    unsafe { ffi::dgeqp3(&rows, &cols, a.as_mut_ptr(), &rows, jpvt.as_mut_ptr(), tau.as_mut_ptr(), work.as_mut_ptr(), &lwork, &mut info) };
    accepted(info, "dgeqp3");
    for (dst, &column) in perm.iter_mut().zip(&jpvt) {
        *dst = usize::try_from(column - 1).expect("dgeqp3 returns one-based pivots");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SingularVectors {
    None,
    Thin,
    Full,
}

pub(crate) fn dgesdd(vectors: SingularVectors, m: usize, n: usize, a: &mut [f64], s: &mut [f64], u: &mut [f64], vt: &mut [f64]) -> bool {
    let k = m.min(n);
    let (job, u_cols, vt_rows) = match vectors {
        SingularVectors::None => (b'N', 0, 0),
        SingularVectors::Thin => (b'S', k, k),
        SingularVectors::Full => (b'A', m, n),
    };
    assert!(k > 0 && a.len() == m * n && s.len() == k && u.len() == m * u_cols && vt.len() == vt_rows * n, "dgesdd operands do not match {m}x{n}");
    let (job, rows, cols, ldvt) = (letter(job), int(m), int(n), int(vt_rows.max(1)));
    let mut iwork: Vec<c_int> = vec![0; 8 * k];
    let mut info = 0;
    let (size, _) = sizes("dgesdd", [m, n, u_cols, vt_rows], || {
        let mut size = 0.;
        unsafe {
            ffi::dgesdd(
                &job,
                &rows,
                &cols,
                a.as_mut_ptr(),
                &rows,
                s.as_mut_ptr(),
                u.as_mut_ptr(),
                &rows,
                vt.as_mut_ptr(),
                &ldvt,
                &mut size,
                &-1,
                iwork.as_mut_ptr(),
                &mut info,
            )
        };
        accepted(info, "dgesdd");
        (size, 0)
    });
    let mut work = workspace(size);
    let lwork = int(work.len());
    unsafe {
        ffi::dgesdd(
            &job,
            &rows,
            &cols,
            a.as_mut_ptr(),
            &rows,
            s.as_mut_ptr(),
            u.as_mut_ptr(),
            &rows,
            vt.as_mut_ptr(),
            &ldvt,
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &mut info,
        )
    };
    accepted(info, "dgesdd");
    info == 0
}

pub(crate) fn dgelsd(m: usize, n: usize, nrhs: usize, a: &mut [f64], b: &mut [f64], s: &mut [f64], rcond: f64) -> Option<usize> {
    let (k, ldb) = (m.min(n), m.max(n));
    assert!(k > 0 && nrhs > 0 && a.len() == m * n && b.len() == ldb * nrhs && s.len() == k, "dgelsd operands do not match {m}x{n}, {nrhs}");
    let (rows, cols, rhs, ldb) = (int(m), int(n), int(nrhs), int(ldb));
    let (mut rank, mut info) = (0, 0);
    let (size, int_size) = sizes("dgelsd", [m, n, nrhs, 0], || {
        let (mut size, mut int_size) = (0., 0);
        unsafe {
            ffi::dgelsd(
                &rows,
                &cols,
                &rhs,
                a.as_mut_ptr(),
                &rows,
                b.as_mut_ptr(),
                &ldb,
                s.as_mut_ptr(),
                &rcond,
                &mut rank,
                &mut size,
                &-1,
                &mut int_size,
                &mut info,
            )
        };
        accepted(info, "dgelsd");
        (size, int_size)
    });
    let levels = ((k as f64 / 26.).log2().floor() as i64 + 1).max(0) as usize;
    let documented = 3 * k * levels + 11 * k;
    let mut iwork: Vec<c_int> = vec![0; documented.max(usize::try_from(int_size).unwrap_or(0)).max(1)];
    let mut work = workspace(size);
    let lwork = int(work.len());
    unsafe {
        ffi::dgelsd(
            &rows,
            &cols,
            &rhs,
            a.as_mut_ptr(),
            &rows,
            b.as_mut_ptr(),
            &ldb,
            s.as_mut_ptr(),
            &rcond,
            &mut rank,
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &mut info,
        )
    };
    accepted(info, "dgelsd");
    (info == 0).then(|| usize::try_from(rank).expect("dgelsd returns a non-negative rank"))
}

pub(crate) fn dgelsy(m: usize, n: usize, nrhs: usize, a: &mut [f64], b: &mut [f64], rcond: f64) -> usize {
    let ldb = m.max(n);
    assert!(m > 0 && n > 0 && nrhs > 0 && a.len() == m * n && b.len() == ldb * nrhs, "dgelsy operands do not match {m}x{n}, {nrhs}");
    let (rows, cols, rhs, ldb) = (int(m), int(n), int(nrhs), int(ldb));
    let mut jpvt: Vec<c_int> = vec![0; n];
    let (mut rank, mut info) = (0, 0);
    let (size, _) = sizes("dgelsy", [m, n, nrhs, 0], || {
        let mut size = 0.;
        unsafe {
            ffi::dgelsy(&rows, &cols, &rhs, a.as_mut_ptr(), &rows, b.as_mut_ptr(), &ldb, jpvt.as_mut_ptr(), &rcond, &mut rank, &mut size, &-1, &mut info)
        };
        accepted(info, "dgelsy");
        (size, 0)
    });
    let mut work = workspace(size);
    let lwork = int(work.len());
    unsafe {
        ffi::dgelsy(&rows, &cols, &rhs, a.as_mut_ptr(), &rows, b.as_mut_ptr(), &ldb, jpvt.as_mut_ptr(), &rcond, &mut rank, work.as_mut_ptr(), &lwork, &mut info)
    };
    accepted(info, "dgelsy");
    usize::try_from(rank).expect("dgelsy returns a non-negative rank")
}

pub(crate) fn dgetrf(n: usize, a: &mut [f64], piv: &mut [usize]) -> usize {
    assert!(n > 0 && a.len() == n * n && piv.len() == n, "dgetrf operands do not match order {n}");
    let order = int(n);
    let mut ipiv: Vec<c_int> = vec![0; n];
    let mut info = 0;
    unsafe { ffi::dgetrf(&order, &order, a.as_mut_ptr(), &order, ipiv.as_mut_ptr(), &mut info) };
    accepted(info, "dgetrf");
    for (dst, &row) in piv.iter_mut().zip(&ipiv) {
        *dst = usize::try_from(row - 1).expect("dgetrf returns one-based pivots");
    }
    usize::try_from(info).expect("info was checked to be non-negative")
}

pub(crate) fn dgetrs(transposed: bool, n: usize, nrhs: usize, lu: &[f64], piv: &[usize], b: &mut [f64]) {
    assert!(n > 0 && nrhs > 0 && lu.len() == n * n && piv.len() == n && b.len() == n * nrhs, "dgetrs operands do not match order {n}, {nrhs}");
    assert!(piv.iter().all(|&row| row < n), "pivot outside the matrix");
    let ipiv: Vec<c_int> = piv.iter().map(|&row| int(row + 1)).collect();
    let (trans, order, rhs) = (letter(if transposed { b'T' } else { b'N' }), int(n), int(nrhs));
    let mut info = 0;
    unsafe { ffi::dgetrs(&trans, &order, &rhs, lu.as_ptr(), &order, ipiv.as_ptr(), b.as_mut_ptr(), &order, &mut info) };
    accepted(info, "dgetrs");
}

pub(crate) fn dgesv(n: usize, nrhs: usize, a: &mut [f64], b: &mut [f64]) -> usize {
    assert!(n > 0 && nrhs > 0 && a.len() == n * n && b.len() == n * nrhs, "dgesv operands do not match order {n}, {nrhs}");
    let (order, rhs) = (int(n), int(nrhs));
    let mut ipiv: Vec<c_int> = vec![0; n];
    let mut info = 0;
    unsafe { ffi::dgesv(&order, &rhs, a.as_mut_ptr(), &order, ipiv.as_mut_ptr(), b.as_mut_ptr(), &order, &mut info) };
    accepted(info, "dgesv");
    usize::try_from(info).expect("info was checked to be non-negative")
}

pub(crate) fn dpotrf(upper: bool, n: usize, a: &mut [f64]) -> usize {
    assert!(n > 0 && a.len() == n * n, "dpotrf operand does not match order {n}");
    let (uplo, order) = (triangle(upper), int(n));
    let mut info = 0;
    unsafe { ffi::dpotrf(&uplo, &order, a.as_mut_ptr(), &order, &mut info) };
    accepted(info, "dpotrf");
    usize::try_from(info).expect("info was checked to be non-negative")
}

pub(crate) fn dpotrs(upper: bool, n: usize, nrhs: usize, factor: &[f64], b: &mut [f64]) {
    assert!(n > 0 && nrhs > 0 && factor.len() == n * n && b.len() == n * nrhs, "dpotrs operands do not match order {n}, {nrhs}");
    let (uplo, order, rhs) = (triangle(upper), int(n), int(nrhs));
    let mut info = 0;
    unsafe { ffi::dpotrs(&uplo, &order, &rhs, factor.as_ptr(), &order, b.as_mut_ptr(), &order, &mut info) };
    accepted(info, "dpotrs");
}

pub(crate) fn dsyevd(vectors: bool, upper: bool, n: usize, a: &mut [f64], w: &mut [f64]) -> bool {
    assert!(n > 0 && a.len() == n * n && w.len() == n, "dsyevd operands do not match order {n}");
    let (job, uplo, order) = (letter(if vectors { b'V' } else { b'N' }), triangle(upper), int(n));
    let mut info = 0;
    let (size, int_size) = sizes("dsyevd", [n, usize::from(vectors), 0, 0], || {
        let (mut size, mut int_size) = (0., 0);
        unsafe { ffi::dsyevd(&job, &uplo, &order, a.as_mut_ptr(), &order, w.as_mut_ptr(), &mut size, &-1, &mut int_size, &-1, &mut info) };
        accepted(info, "dsyevd");
        (size, int_size)
    });
    let mut work = workspace(size);
    let mut iwork: Vec<c_int> = vec![0; usize::try_from(int_size).unwrap_or(0).max(1)];
    let (lwork, liwork) = (int(work.len()), int(iwork.len()));
    unsafe { ffi::dsyevd(&job, &uplo, &order, a.as_mut_ptr(), &order, w.as_mut_ptr(), work.as_mut_ptr(), &lwork, iwork.as_mut_ptr(), &liwork, &mut info) };
    accepted(info, "dsyevd");
    info == 0
}

pub(crate) fn dtrtrs(upper: bool, transposed: bool, n: usize, nrhs: usize, t: &[f64], b: &mut [f64]) -> usize {
    assert!(n > 0 && nrhs > 0 && t.len() == n * n && b.len() == n * nrhs, "dtrtrs operands do not match order {n}, {nrhs}");
    let (uplo, trans, diag) = (triangle(upper), letter(if transposed { b'T' } else { b'N' }), letter(b'N'));
    let (order, rhs) = (int(n), int(nrhs));
    let mut info = 0;
    unsafe { ffi::dtrtrs(&uplo, &trans, &diag, &order, &rhs, t.as_ptr(), &order, b.as_mut_ptr(), &order, &mut info) };
    accepted(info, "dtrtrs");
    usize::try_from(info).expect("info was checked to be non-negative")
}
