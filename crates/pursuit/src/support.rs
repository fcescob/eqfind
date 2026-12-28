use eqfind_core::Mat;
use eqfind_core::linalg::{self, LinAlgError, Svd, axpy, dot, pairwise_sum};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PursuitError {
    LinAlg(LinAlgError),
    Arithmetic(&'static str),
    Value(&'static str),
}

impl std::fmt::Display for PursuitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LinAlg(e) => write!(f, "linear algebra failed: {e}"),
            Self::Arithmetic(what) => write!(f, "arithmetic error: {what}"),
            Self::Value(what) => write!(f, "value error: {what}"),
        }
    }
}

impl std::error::Error for PursuitError {}

impl From<LinAlgError> for PursuitError {
    fn from(e: LinAlgError) -> Self {
        Self::LinAlg(e)
    }
}

#[inline]
fn less(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

const SMALL_QUICKSORT: usize = 15;

fn heapsort(v: &[f64], a: &mut [usize]) {
    let mut n = a.len();
    let sift = |a: &mut [usize], tmp: usize, mut i: usize, n: usize| {
        let mut j = i << 1;
        while j <= n {
            if j < n && less(v[a[j - 1]], v[a[j]]) {
                j += 1;
            }
            if less(v[tmp], v[a[j - 1]]) {
                a[i - 1] = a[j - 1];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        a[i - 1] = tmp;
    };
    for l in (1..=n >> 1).rev() {
        let tmp = a[l - 1];
        sift(a, tmp, l, n);
    }
    while n > 1 {
        let tmp = a[n - 1];
        a[n - 1] = a[0];
        n -= 1;
        sift(a, tmp, 1, n);
    }
}

pub(crate) fn argsort(v: &[f64]) -> Vec<usize> {
    let num = v.len();
    let mut t: Vec<usize> = (0..num).collect();
    if num < 2 {
        return t;
    }
    let mut stack: Vec<(usize, usize, i32)> = Vec::with_capacity(64);
    let (mut pl, mut pr) = (0usize, num - 1);
    let mut depth = (usize::BITS - 1 - num.leading_zeros()) as i32 * 2;
    loop {
        if depth < 0 {
            heapsort(v, &mut t[pl..=pr]);
        } else {
            while pr - pl > SMALL_QUICKSORT {
                let pm = pl + ((pr - pl) >> 1);
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                if less(v[t[pr]], v[t[pm]]) {
                    t.swap(pr, pm);
                }
                if less(v[t[pm]], v[t[pl]]) {
                    t.swap(pm, pl);
                }
                let pivot = v[t[pm]];
                let (mut pi, mut pj) = (pl, pr - 1);
                t.swap(pm, pj);
                loop {
                    loop {
                        pi += 1;
                        if !less(v[t[pi]], pivot) {
                            break;
                        }
                    }
                    loop {
                        pj -= 1;
                        if !less(pivot, v[t[pj]]) {
                            break;
                        }
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi, pj);
                }
                t.swap(pi, pr - 1);
                depth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, depth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, depth));
                    pl = pi + 1;
                }
            }
            for pi in pl + 1..=pr {
                let held = t[pi];
                let key = v[held];
                let mut pj = pi;
                while pj > pl && less(key, v[t[pj - 1]]) {
                    t[pj] = t[pj - 1];
                    pj -= 1;
                }
                t[pj] = held;
            }
        }
        match stack.pop() {
            Some((l, r, d)) => (pl, pr, depth) = (l, r, d),
            None => return t,
        }
    }
}

pub(crate) fn min(v: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.min(x);
    }
    m
}

pub(crate) fn max(v: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        m = m.max(x);
    }
    m
}

#[inline]
pub(crate) fn sign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        x
    }
}

#[inline]
pub(crate) fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

#[inline]
pub(crate) fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn norm_along(v: &[f64], squares: &mut Vec<f64>) -> f64 {
    squares.clear();
    squares.extend(v.iter().map(|x| x * x));
    pairwise_sum(squares).sqrt()
}

pub(crate) fn row_norms(a: &Mat) -> Vec<f64> {
    let mut squares = Vec::with_capacity(a.cols());
    a.row_iter().map(|r| norm_along(r, &mut squares)).collect()
}

pub(crate) fn col_norms(a: &Mat) -> Vec<f64> {
    let mut out = vec![0.; a.cols()];
    for r in a.row_iter() {
        for (o, &x) in out.iter_mut().zip(r) {
            *o += x * x;
        }
    }
    out.iter_mut().for_each(|x| *x = x.sqrt());
    out
}

#[inline]
pub(crate) fn power(x: f64, e: f64) -> f64 {
    if e == 2. {
        x * x
    } else if e == 0.5 {
        x.sqrt()
    } else if e == -1. {
        1. / x
    } else if e == 1. {
        x
    } else {
        x.powf(e)
    }
}

pub(crate) fn matmul(a: &Mat, b: &Mat) -> Mat {
    if a.is_finite() && b.is_finite() {
        return a.matmul(b);
    }
    let mut out = Mat::zeros(a.rows(), b.cols());
    if b.cols() > 0 {
        for (row, dst) in a.row_iter().zip(out.as_mut_slice().chunks_exact_mut(b.cols())) {
            for (&w, other) in row.iter().zip(b.row_iter()) {
                axpy(w, other, dst);
            }
        }
    }
    out
}

pub(crate) fn reject(qt: &Mat, v: &[f64]) -> Vec<f64> {
    let shadow = qt.tmatvec(&qt.matvec(v));
    v.iter().zip(&shadow).map(|(a, b)| a - b).collect()
}

pub(crate) fn argmax_abs(v: &[f64]) -> usize {
    let mut best = 0;
    let mut peak = f64::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        let a = x.abs();
        if a.is_nan() {
            return i;
        }
        if a > peak {
            (best, peak) = (i, a);
        }
    }
    best
}

pub(crate) fn flatnonzero(v: &[f64], test: impl Fn(f64) -> bool) -> Vec<usize> {
    v.iter().enumerate().filter(|(_, x)| test(**x)).map(|(i, _)| i).collect()
}

fn lascl(cfrom: f64, cto: f64, data: &mut [f64]) {
    let small = f64::MIN_POSITIVE;
    let big = 1. / small;
    let (mut from, mut to) = (cfrom, cto);
    loop {
        let from1 = from * small;
        let (factor, done);
        if from1 == from {
            (factor, done) = (to / from, true);
        } else {
            let to1 = to / big;
            if to1 == to {
                (factor, done) = (to, true);
            } else if from1.abs() > to.abs() && to != 0. {
                (factor, done) = (small, false);
                from = from1;
            } else if to1.abs() > from.abs() {
                (factor, done) = (big, false);
                to = to1;
            } else {
                (factor, done) = (to / from, true);
            }
        }
        data.iter_mut().for_each(|v| *v *= factor);
        if done {
            return;
        }
    }
}

fn safe_band() -> (f64, f64) {
    let small = f64::MIN_POSITIVE.sqrt() / f64::EPSILON;
    (small, 1. / small)
}

fn guarded(a: &Mat, decompose: impl Fn(&Mat) -> Result<Svd, LinAlgError>) -> Result<Svd, LinAlgError> {
    let (small, big) = safe_band();
    let peak = linalg::max_abs(a.as_slice());
    let bound = if peak > 0. && peak < small {
        small
    } else if peak > big && peak.is_finite() {
        big
    } else {
        return decompose(a);
    };
    let mut scaled = a.clone();
    lascl(peak, bound, scaled.as_mut_slice());
    let mut out = decompose(&scaled)?;
    lascl(bound, peak, &mut out.s);
    Ok(out)
}

pub(crate) fn lstsq(a: &Mat, b: &[f64], rcond: f64) -> Result<Vec<f64>, LinAlgError> {
    let (small, big) = safe_band();
    let peak = linalg::max_abs(a.as_slice());
    if !(peak > 0. && peak.is_finite()) || (small..=big).contains(&peak) {
        return Ok(linalg::lstsq(a, b, Some(rcond))?.x);
    }
    let exponent = -(peak.log2().floor() as i32);
    let (first, second) = (2f64.powi(exponent / 2), 2f64.powi(exponent - exponent / 2));
    let mut x = linalg::lstsq(&a.map(|v| v * first * second), b, Some(rcond))?.x;
    x.iter_mut().for_each(|v| *v = *v * first * second);
    Ok(x)
}

pub(crate) fn svd(a: &Mat) -> Result<Svd, LinAlgError> {
    guarded(a, linalg::svd)
}

pub(crate) fn svd_full(a: &Mat) -> Result<Svd, LinAlgError> {
    guarded(a, linalg::svd_full)
}

pub(crate) fn pinv(a: &Mat) -> Result<Mat, LinAlgError> {
    let (m, n) = a.shape();
    if m == 0 || n == 0 {
        return Ok(Mat::zeros(n, m));
    }
    let Svd { u, s, vt } = svd(a)?;
    let cutoff = 1e-15 * s[0];
    let mut weighted = u.t();
    for (l, &value) in s.iter().enumerate() {
        let inverse = if value > cutoff { 1. / value } else { 0. };
        weighted.row_mut(l).iter_mut().for_each(|x| *x *= inverse);
    }
    Ok(vt.t().matmul(&weighted))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argsort_orders_and_puts_nan_last() {
        let v = [3., f64::NAN, -1., 2., 2., 0.];
        let order = argsort(&v);
        assert_eq!(order[5], 1);
        let sorted: Vec<f64> = order[..5].iter().map(|&i| v[i]).collect();
        assert_eq!(sorted, [-1., 0., 2., 2., 3.]);
    }

    #[test]
    fn argsort_of_long_tied_input_is_a_permutation() {
        let v: Vec<f64> = (0..200).map(|i| f64::from(i % 3)).collect();
        let order = argsort(&v);
        let mut seen = vec![false; v.len()];
        order.iter().for_each(|&i| seen[i] = true);
        assert!(seen.iter().all(|s| *s));
        assert!(order.windows(2).all(|w| v[w[0]] <= v[w[1]]));
    }

    #[test]
    fn reductions_propagate_nan() {
        assert!(min(&[1., f64::NAN]).is_nan());
        assert!(max(&[f64::NAN, 1.]).is_nan());
        assert_eq!(argmax_abs(&[1., -3., f64::NAN, 9.]), 2);
        assert_eq!(argmax_abs(&[1., -3., 3.]), 1);
    }

    #[test]
    fn products_keep_ieee_semantics() {
        let a = Mat::from_rows(&[[0., 1.]]);
        let b = Mat::from_rows(&[[f64::INFINITY], [2.]]);
        assert!(matmul(&a, &b)[(0, 0)].is_nan());
        let q = Mat::from_rows(&[[0.6, 0.8, 0.]]);
        assert_eq!(reject(&q, &[3., 4., 5.]), [0., 0., 5.]);
    }

    #[test]
    fn decompositions_survive_extreme_scales() {
        let unit = Mat::from_rows(&[[3., 1.], [1., 2.], [0., 1.]]);
        let reference = linalg::svd(&unit).unwrap();
        for scale in [1e200, 1e-200] {
            let a = unit.map(|v| v * scale);
            let huge = svd(&a).unwrap();
            for (s, r) in huge.s.iter().zip(&reference.s) {
                assert!((s / scale / r - 1.).abs() < 1e-14);
            }
            let inverse = pinv(&a).unwrap();
            let identity = inverse.matmul(&a);
            for i in 0..2 {
                for j in 0..2 {
                    assert!((identity[(i, j)] - f64::from(u8::from(i == j))).abs() < 1e-13);
                }
            }
        }
        assert!(svd(&Mat::from_rows(&[[f64::NAN, 1.]])).is_err());
        assert!(svd(&Mat::from_rows(&[[f64::INFINITY, 1.]])).is_err());
    }
}
