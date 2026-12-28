use std::cmp::Ordering;

use eqfind_core::Expr;
use eqfind_core::linalg::pairwise_sum;
use eqfind_phase::PhaseError;
use eqfind_phase::similarity::number;

use crate::Failure;

#[inline]
pub(crate) fn min_first(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

#[inline]
pub(crate) fn max_first(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[inline]
pub(crate) fn by_score(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

pub(crate) fn round2_decimal(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let a = x.abs();
    let scaled = a * 100.;
    let rounded = if (a * 8.).fract() == 0. && scaled.fract() == 0.5 { scaled.round_ties_even() / 100. } else { format!("{a:.2}").parse().unwrap_or(a) };
    rounded.copysign(x)
}

#[inline]
pub(crate) fn round2(x: f64) -> f64 {
    (x * 100.).round_ties_even() / 100.
}

pub(crate) fn std(v: &[f64]) -> f64 {
    eqfind_core::linalg::std(v)
}

pub(crate) fn row_norm(v: &[f64], scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(v.iter().map(|a| a * a));
    pairwise_sum(scratch).sqrt()
}

fn not_finite(x: f64) -> Failure {
    if x.is_nan() { Failure::Value("cannot convert float NaN to integer".into()) } else { Failure::Arithmetic("cannot convert float infinity to integer") }
}

impl From<PhaseError> for Failure {
    fn from(e: PhaseError) -> Failure {
        match e {
            PhaseError::LinAlg(e) => Failure::LinAlg(e),
            PhaseError::Arithmetic(what) => Failure::Arithmetic(what),
            PhaseError::Value(what) => Failure::Value(what.into()),
        }
    }
}

pub(crate) fn short(v: f64) -> Result<Expr, Failure> {
    let scaled = 100. * v;
    if !scaled.is_finite() {
        return Err(not_finite(scaled));
    }
    let p = scaled.round_ties_even();
    if p != 0. && (v - p / 100.).abs() < 1e-10 * v.abs() {
        return Ok(if p.abs() < 2f64.powi(120) { Expr::rat(p as i128, 100) } else { Expr::float(v) });
    }
    Ok(number(v, 0.)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_to_two_decimals() {
        for (x, rounded) in [
            (0.125, 0.12),
            (0.375, 0.38),
            (2.675, 2.67),
            (-2.675, -2.67),
            (1.005, 1.0),
            (0.045, 0.04),
            (-0.035, -0.04),
            (99.995, 100.),
            (49.995, 49.99),
            (12.345, 12.35),
            (0.285, 0.28),
            (0.6552885923981311, 0.66),
            (-7.125, -7.12),
        ] {
            assert_eq!(round2_decimal(x), rounded, "round({x}, 2)");
        }
    }

    #[test]
    fn printed_numbers() {
        let text = |v: f64| short(v).unwrap().to_string();
        assert_eq!(text(0.37), "37/100");
        assert_eq!(text(1. / 3.), "1/3");
        assert_eq!(text(-7.), "-7");
        assert_eq!(text(2.5), "5/2");
        assert_eq!(text(0.123456), "0.123456");
        assert_eq!(short(0.005).unwrap(), Expr::float(0.005));
        assert_eq!(short(1e-5).unwrap(), Expr::float(1e-5));
        assert_eq!(short(0.015).unwrap(), Expr::float(0.015));
        assert_eq!(short(0.).unwrap(), Expr::float(0.));
        assert!(matches!(short(f64::NAN), Err(Failure::Value(_))));
        assert!(matches!(short(f64::INFINITY), Err(Failure::Arithmetic(_))));
    }

    #[test]
    fn extrema_keep_the_first_operand_on_nan() {
        assert!(min_first(f64::NAN, 1.).is_nan());
        assert_eq!(min_first(1., f64::NAN), 1.);
        assert!(max_first(f64::NAN, 1.).is_nan());
        assert_eq!(max_first(1e-90, f64::NAN), 1e-90);
    }
}
