use std::cmp::Ordering;

use eqfind_core::Mat;
use eqfind_core::linalg::{Complex64, LinAlgError, eigvals};

pub(crate) fn lesser(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

pub(crate) fn greater(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

fn trim(c: &[f64]) -> &[f64] {
    let keep = c.iter().rposition(|&v| v != 0.).map_or(1, |i| i + 1);
    &c[..keep.min(c.len())]
}

pub(crate) fn polyder(c: &[f64]) -> Vec<f64> {
    if c.len() <= 1 {
        return c.iter().take(1).map(|v| v * 0.).collect();
    }
    c.iter().enumerate().skip(1).map(|(j, v)| j as f64 * v).collect()
}

fn polymul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (a, b) = (trim(a), trim(b));
    let (long, short) = if b.len() > a.len() { (b, a) } else { (a, b) };
    let product: Vec<f64> = (0..long.len() + short.len() - 1)
        .map(|m| {
            let from = (m + 1).saturating_sub(short.len());
            (from..=m.min(long.len() - 1)).fold(0., |sum, j| sum + long[j] * short[m - j])
        })
        .collect();
    trim(&product).to_vec()
}

fn polysub(a: &[f64], b: &[f64]) -> Vec<f64> {
    let (a, b) = (trim(a), trim(b));
    let difference: Vec<f64> = (0..a.len().max(b.len()))
        .map(|i| match (a.get(i), b.get(i)) {
            (Some(x), Some(y)) => x - y,
            (Some(x), None) => *x,
            (None, Some(y)) => -y,
            (None, None) => unreachable!("index below the longer length"),
        })
        .collect();
    trim(&difference).to_vec()
}

pub(crate) fn polyval(x: f64, c: &[f64]) -> f64 {
    let mut value = c[c.len() - 1] + x * 0.;
    for a in c.iter().rev().skip(1) {
        value = a + value * x;
    }
    value
}

fn polyroots(c: &[f64]) -> Result<Vec<Complex64>, LinAlgError> {
    let c = trim(c);
    if c.len() < 2 {
        return Ok(Vec::new());
    }
    if c.len() == 2 {
        return Ok(vec![Complex64::new(-c[0] / c[1], 0.)]);
    }
    let n = c.len() - 1;
    let mut companion = Mat::zeros(n, n);
    for i in 1..n {
        companion[(i, i - 1)] = 1.;
    }
    for i in 0..n {
        companion[(i, n - 1)] -= c[i] / c[n];
    }
    eigvals(&companion)
}

pub(crate) fn regular_interval(p: &[f64], q: &[f64]) -> Result<(f64, f64), LinAlgError> {
    let wronskian = polysub(&polymul(&polyder(p), q), &polymul(&polyder(q), p));
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for root in polyroots(q)?.into_iter().chain(polyroots(&wronskian)?) {
        if root.im.abs() <= 1e-8 * (1. + root.re.abs()) {
            if root.re < 0. {
                lo = lo.max(root.re);
            } else if root.re > 0. {
                hi = hi.min(root.re);
            }
        }
    }
    Ok((lo, hi))
}

pub(crate) fn expm1(z: Complex64) -> Complex64 {
    let half = (z.im / 2.).sin();
    Complex64::new(z.re.exp_m1().mul_add(z.im.cos(), -(2. * half * half)), z.re.exp() * z.im.sin())
}

pub(crate) fn cmul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re.mul_add(b.re, -(a.im * b.im)), a.re.mul_add(b.im, a.im * b.re))
}

pub(crate) fn unique_rows(rows: &Mat) -> Mat {
    let mut order: Vec<usize> = (0..rows.rows()).collect();
    let compare = |a: &usize, b: &usize| {
        rows.row(*a).iter().zip(rows.row(*b)).map(|(x, y)| x.partial_cmp(y).unwrap_or(Ordering::Equal)).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
    };
    order.sort_by(compare);
    order.dedup_by(|a, b| compare(a, b).is_eq());
    rows.select_rows(&order)
}
