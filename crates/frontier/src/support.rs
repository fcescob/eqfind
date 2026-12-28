use eqfind_core::Mat;
use eqfind_core::linalg::{dot, pairwise_sum};

#[inline]
pub(crate) fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[inline]
pub(crate) fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
pub(crate) fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

pub(crate) fn amin(v: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &x in v {
        if x.is_nan() {
            return x;
        }
        m = m.min(x);
    }
    m
}

pub(crate) fn amax(v: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in v {
        if x.is_nan() {
            return x;
        }
        m = m.max(x);
    }
    m
}

#[inline]
pub(crate) fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn norm_pairwise(v: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(v.iter().map(|x| x * x));
    pairwise_sum(scratch).sqrt()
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
pub(crate) fn round_places(x: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (x * scale).round_ties_even() / scale
}

pub(crate) fn varies(x: &Mat) -> bool {
    let (n, d) = x.shape();
    (0..d).any(|j| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..n {
            let v = x[(i, j)];
            if v.is_nan() {
                return true;
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
        n > 0 && hi - lo != 0.
    })
}

#[inline]
pub(crate) fn all_nonzero(v: &[f64]) -> bool {
    v.iter().all(|x| *x != 0.)
}

pub(crate) fn bypasses(d: usize) -> Vec<(usize, usize, f64, f64)> {
    let mut pairs = Vec::new();
    for i in 0..=d {
        for j in i + 1..=d {
            let left: &[f64] = if i == 0 { &[0.] } else { &[1., -1.] };
            for &a in left {
                for b in [1., -1.] {
                    pairs.push((i, j, a, b));
                }
            }
        }
    }
    pairs
}

pub(crate) fn comb(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut out: u128 = 1;
    for i in 0..k {
        out = out * (n - i) as u128 / (i + 1) as u128;
        if out > usize::MAX as u128 {
            return usize::MAX;
        }
    }
    out as usize
}
