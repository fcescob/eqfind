use std::sync::LazyLock;

use eqfind_core::expr::{Special, add_all, div, fun, limit_denominator, mul_all, neg, pow};
use eqfind_core::linalg::{LinAlgError, lstsq_gelsy, lstsq_gelsy_mat, max_abs, ptp};
use eqfind_core::{Expr, Mat, Node, Num};
use eqfind_native::libm;

use crate::Failure;

pub(crate) fn short(v: f64) -> Result<Expr, Failure> {
    if v.is_nan() {
        return Err(Failure::Value("cannot convert NaN to integer ratio"));
    }
    if v.is_infinite() {
        return Err(Failure::Arithmetic("cannot convert Infinity to integer ratio"));
    }
    if let Some(n) = limit_denominator(v, 256)
        && !n.is_zero()
        && (n.to_f64() - v).abs() <= 2e-9 * v.abs()
    {
        return Ok(Expr::rat(n.numer(), n.denom()));
    }
    Ok(Expr::float(v))
}

pub(crate) fn sum(terms: &[Expr], weights: &[f64]) -> Result<Expr, Failure> {
    let mut parts = Vec::new();
    for (e, &c) in terms.iter().zip(weights) {
        if c != 0. {
            parts.push(short(c)? * e);
        }
    }
    Ok(add_all(parts))
}

pub(crate) fn valid(t: &[f64]) -> bool {
    let m = max_abs(t);
    1e-70 < m && m < 1e55 && ptp(t) > 1e-13 * m
}

pub(crate) fn signature(t: &[f64]) -> Option<Vec<i64>> {
    let x = &t[..t.len().min(24)];
    let mut at = 0;
    for (i, v) in x.iter().enumerate() {
        if v.is_nan() {
            at = i;
            break;
        }
        if v.abs() > x[at].abs() {
            at = i;
        }
    }
    let m = *x.get(at)?;
    if m == 0. {
        return None;
    }
    let scale = 1e9 / m;
    Some(x.iter().map(|v| (v * scale).round_ties_even() as i64).collect())
}

pub(crate) fn round2(x: f64) -> f64 {
    (x * 100.).round_ties_even() / 100.
}

pub(crate) fn round2_decimal(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.2}").parse().unwrap_or(x)
}

pub(crate) fn sign(x: f64) -> f64 {
    libm::np_sign(x)
}

pub(crate) fn square(x: f64) -> f64 {
    libm::pow(x, 2.)
}

pub(crate) fn peak_abs(p: &[f64]) -> f64 {
    let mut m = p[0].abs();
    for v in &p[1..] {
        if v.abs() > m {
            m = v.abs();
        }
    }
    m
}

pub(crate) fn min_max(v: &[f64]) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in v {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        lo = lo.min(x);
        hi = hi.max(x);
    }
    (lo, hi)
}

pub(crate) fn all_nonzero(v: &[f64]) -> bool {
    v.iter().all(|x| *x != 0.)
}

pub(crate) fn norms(m: &Mat) -> Vec<f64> {
    let mut out = m.col_norms();
    for v in &mut out {
        if *v < 1e-90 {
            *v = 1e-90;
        }
    }
    out
}

pub(crate) fn unit_columns(m: &Mat, sizes: &[f64]) -> Mat {
    let mut out = m.clone();
    for row in out.as_mut_slice().chunks_exact_mut(sizes.len()) {
        for (v, s) in row.iter_mut().zip(sizes) {
            *v /= s;
        }
    }
    out
}

pub(crate) fn weigh_rows(m: &Mat, w: &[f64]) -> Mat {
    let mut out = m.clone();
    if m.cols() > 0 {
        for (row, w) in out.as_mut_slice().chunks_exact_mut(m.cols()).zip(w) {
            for v in row {
                *v *= w;
            }
        }
    }
    out
}

pub(crate) fn difference(a: &Mat, b: &Mat) -> Mat {
    let mut out = a.clone();
    for (v, w) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *v -= w;
    }
    out
}

pub(crate) fn ls(a: &Mat, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    Ok(lstsq_gelsy(a, b, Some(2e-12))?.x)
}

pub(crate) fn ls_mat(a: &Mat, b: &Mat) -> Result<Mat, LinAlgError> {
    Ok(lstsq_gelsy_mat(a, b, Some(2e-12))?.x)
}

static IMAGINARY: LazyLock<Expr> = LazyLock::new(|| Expr::symbol("_I"));

pub(crate) fn snap(e: &Expr) -> Expr {
    let unchanged = |new: &Expr, old: &Expr| new == old;
    let rebuilt = match e.node() {
        Node::Num(Num::Float(v)) => {
            let whole = v.round_ties_even();
            return if v.abs() < 30. && (v - whole).abs() < 0.02 { Expr::int(whole as i128) } else { e.clone() };
        }
        Node::Add(args) | Node::Mul(args) => {
            let new: Vec<Expr> = args.iter().map(snap).collect();
            if new.iter().zip(args.iter()).all(|(new, old)| unchanged(new, old)) {
                return e.clone();
            }
            if e.is_add() { add_all(new) } else { mul_all(new) }
        }
        Node::Pow(base, exponent) => {
            let (base, exponent) = match (snap(base), snap(exponent)) {
                (b, x) if unchanged(&b, base) && unchanged(&x, exponent) => return e.clone(),
                changed => changed,
            };
            if exponent == Expr::half() && base.as_num().is_some_and(Num::is_negative) {
                return pow(&neg(&base), &exponent) * &*IMAGINARY;
            }
            pow(&base, &exponent)
        }
        Node::Fun(f, argument) => {
            let new = snap(argument);
            if unchanged(&new, argument) {
                return e.clone();
            }
            fun(*f, &new)
        }
        _ => return e.clone(),
    };
    if rebuilt.has_special() && rebuilt.any(&|n| matches!(n.node(), Node::Special(Special::I))) {
        return if e.has_float() { Expr::float(1.) * &*IMAGINARY } else { IMAGINARY.clone() };
    }
    rebuilt
}

fn expand_sums(sums: &[Expr]) -> Vec<Expr> {
    if sums.len() == 1 {
        return sums[0].add_args().to_vec();
    }
    let (left, right) = sums.split_at(sums.len() / 2);
    let (left, right) = (expand_sums(left), expand_sums(right));
    let mut terms = Vec::with_capacity(left.len() * right.len());
    for a in &left {
        for b in &right {
            terms.push(mul_all([a.clone(), b.clone()]));
        }
    }
    add_all(terms).add_args().to_vec()
}

fn expand_product(e: &Expr) -> Expr {
    let (mut n, mut d) = e.fraction();
    if d.is_mul() {
        if n.is_mul() {
            n = expand_product(&n);
        }
        d = expand_product(&d);
    }
    let expr = div(&n, &d);
    let Node::Mul(args) = expr.node() else { return expr };
    let (sums, plain): (Vec<Expr>, Vec<Expr>) = args.iter().cloned().partition(Expr::is_add);
    if sums.is_empty() {
        return expr;
    }
    let plain = mul_all(plain);
    add_all(expand_sums(&sums).into_iter().map(|term| mul_all([plain.clone(), term])))
}

pub(crate) fn expand_mul_shallow(e: &Expr) -> Expr {
    let mut e = e.clone();
    while e.is_mul() {
        let next = expand_product(&e);
        if next == e {
            break;
        }
        e = next;
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_to_two_decimals() {
        assert_eq!(round2_decimal(0.015), 0.01);
        assert_eq!(round2(0.015), 0.02);
        assert_eq!(round2_decimal(0.125), 0.12);
        assert_eq!(round2(0.125), 0.12);
        assert_eq!(round2_decimal(2.675), 2.67);
        assert_eq!(round2(-1.005), -1.0);
    }

    #[test]
    fn short_reads_fractions_only_when_close() {
        assert_eq!(short(0.75).unwrap(), Expr::rat(3, 4));
        assert_eq!(short(-3.0).unwrap(), Expr::int(-3));
        assert_eq!(short(1. / 3.).unwrap(), Expr::rat(1, 3));
        assert_eq!(short(0.3333).unwrap(), Expr::float(0.3333));
        assert_eq!(short(0.).unwrap(), Expr::float(0.));
        assert!(matches!(short(f64::NAN), Err(Failure::Value(_))));
        assert!(matches!(short(f64::INFINITY), Err(Failure::Arithmetic(_))));
    }

    #[test]
    fn signature_is_scale_free_and_refuses_a_zero_peak() {
        let t: Vec<f64> = (1..=30).map(|k| k as f64 * 0.37).collect();
        let scaled: Vec<f64> = t.iter().map(|v| -4.5 * v).collect();
        assert_eq!(signature(&t), signature(&scaled));
        assert_eq!(signature(&t).unwrap().len(), 24);
        assert_eq!(signature(&[0.; 30]), None);
    }

    #[test]
    fn snapping_keeps_the_terms_beside_a_number_off_the_real_line() {
        let x = Expr::inputs(2);
        let student = &x[0] * (Expr::float(2.72) * &x[1] + (Expr::float(0.004) * &x[1] - Expr::float(0.525)).sqrt()) + Expr::float(1.01) * &x[1];
        let snapped = snap(&student);
        assert!(!snapped.has_special());
        assert_eq!(snapped.add_args().len(), 2);
        assert!(snapped.add_args().iter().any(|term| *term == x[1]));
        let exact = &x[0] * Expr::float(2.72) + x[1].sqrt();
        assert_eq!(snap(&exact), exact);
        assert!(snap(&(&x[0] + (Expr::float(0.004) * &x[1] + Expr::float(0.001)).recip())).has_special());
    }

    #[test]
    fn shallow_expansion_stops_at_the_top_product() {
        let x = Expr::inputs(2);
        let inner = (&x[0] + 1) * (&x[1] + 2);
        let e = &x[0] * (&x[1] + inner.sin());
        let expanded = expand_mul_shallow(&e);
        assert_eq!(expanded, &x[0] * &x[1] + &x[0] * inner.sin());
        assert_eq!(expand_mul_shallow(&x[0]), x[0]);
    }
}
