use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use eqfind_expr::Expr;
use eqfind_linalg::{Mat, all_finite, max_abs};

use crate::formula::Formula;
use crate::table::Columns;

#[derive(Clone, Default)]
pub struct Aside(Arc<Mutex<Vec<(Expr, String)>>>);

impl Aside {
    pub fn put(&self, expr: &Expr, method: &str) {
        self.0.lock().unwrap().push((expr.clone(), method.to_owned()));
    }

    pub fn all(&self) -> Vec<(Expr, String)> {
        self.0.lock().unwrap().clone()
    }
}

thread_local! {
    static ASIDE: RefCell<Option<Aside>> = const { RefCell::new(None) };
}

pub fn aside() -> Option<Aside> {
    ASIDE.with_borrow(Option::clone)
}

pub fn setting_aside<T>(place: Option<Aside>, search: impl FnOnce() -> T) -> T {
    let before = ASIDE.replace(place);
    let found = search();
    ASIDE.set(before);
    found
}

pub fn predict(expr: &Expr, cols: &Columns) -> Option<Vec<f64>> {
    if expr.has_special() {
        return None;
    }
    let pred = cols.eval(expr);
    all_finite(&pred).then_some(pred)
}

const MATCH_RTOL: f64 = 1e-8;

// Transform readings during the reduction instead of allocating normalized,
// centered and residual vectors. Use the same block size and reduction tree
// as the matrix sums.
fn paired_sum(a: &[f64], b: &[f64], term: impl Fn(f64, f64) -> f64 + Copy) -> f64 {
    if a.len() > 128 {
        let half = (a.len() / 2) & !7;
        let (al, ar) = a.split_at(half);
        let (bl, br) = b.split_at(half);
        return paired_sum(al, bl, term) + paired_sum(ar, br, term);
    }
    let (a, at) = a.as_chunks::<8>();
    let (b, bt) = b.as_chunks::<8>();
    let mut r = [0.; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            r[i] += term(a[i], b[i]);
        }
    }
    let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    at.iter().zip(bt).fold(sum, |s, (&x, &y)| s + term(x, y))
}

struct Spread {
    scale: f64,
    ss: f64,
}

impl Spread {
    fn centered(y: &[f64], scale: impl Fn(f64) -> f64 + Copy) -> f64 {
        // The true mean can lie between adjacent readings. Keep the offset
        // separate instead of rounding it away by adding the origin back.
        let origin = scale(y[0]);
        let offset = paired_sum(y, y, |v, _| scale(v) - origin) / y.len() as f64;
        paired_sum(y, y, |v, _| (scale(v) - origin - offset).powi(2))
    }

    fn new(y: &[f64]) -> Option<Self> {
        let ss = Self::centered(y, |v| v);
        // Stay in the original units when even the squared matching
        // tolerance is in the normal range.
        if ss.is_finite() && ss * (MATCH_RTOL * MATCH_RTOL) >= f64::MIN_POSITIVE * y.len() as f64 {
            return Some(Self { scale: 1., ss });
        }
        let peak = max_abs(y);
        if !peak.is_finite() {
            return None;
        }
        // A power of two preserves adjacent readings. Clamp the inverse
        // exponent so even MAX and the smallest subnormal have a normal scale.
        let scale = f64::from_bits((2046 - (peak.to_bits() >> 52)).max(1) << 52);
        Some(Self { scale, ss: Self::centered(y, |v| v * scale) })
    }

    fn error(&self, pred: &[f64], y: &[f64], factor: f64) -> f64 {
        if self.scale == 1. && factor == 1. {
            return paired_sum(pred, y, |p, v| (p - v).powi(2));
        }
        paired_sum(pred, y, |p, v| ((p * self.scale - v * self.scale) * factor).powi(2))
    }

    fn close(&self, pred: &[f64], y: &[f64], rtol: f64, atol_factor: f64) -> bool {
        let atol = atol_factor * (self.ss / y.len() as f64).sqrt();
        let close = |p: f64, t: f64| (p - t).abs() <= atol + rtol * t.abs();
        if self.scale == 1. {
            return pred.iter().zip(y).all(|(&p, &v)| close(p, v));
        }
        // With no absolute floor, scaling down could erase tiny mismatches.
        let scale = if atol == 0. { self.scale.max(1.) } else { self.scale };
        pred.iter().zip(y).all(|(&p, &v)| close(p * scale, v * scale))
    }
}

pub fn matched(expr: &Expr, method: &str, x: &Mat, y: &[f64]) -> Option<Formula> {
    if y.is_empty() || x.rows() != y.len() {
        return None;
    }
    let pred = predict(expr, &Columns::new(x))?;
    if pred != y {
        let spread = Spread::new(y)?;
        if spread.ss == 0. || spread.error(&pred, y, 1.).sqrt() > MATCH_RTOL * spread.ss.sqrt() || !spread.close(&pred, y, MATCH_RTOL, 1e-11) {
            return None;
        }
    }
    Some(Formula::new(expr.clone(), x.cols(), method, y.len()))
}

pub fn agrees(expr: &Expr, cols: &Columns, y: &[f64], rtol: f64, atol_factor: f64) -> bool {
    if y.is_empty() || cols.rows() != y.len() {
        return false;
    }
    predict(expr, cols).is_some_and(|pred| Spread::new(y).is_some_and(|s| s.close(&pred, y, rtol, atol_factor)))
}

pub fn fvu(pred: &[f64], truth: &[f64]) -> Option<f64> {
    if truth.is_empty() || pred.len() != truth.len() {
        return None;
    }
    if pred == truth {
        return all_finite(truth).then_some(0.);
    }
    let spread = Spread::new(truth)?;
    if spread.ss == 0. {
        return None;
    }
    // Nonfinite predictions propagate through the sum, so there is no
    // separate scan. Rescale only when the squares, not the ratio, may
    // have exceeded the representable range.
    let ss = spread.error(pred, truth, 1.);
    let value = if ss == f64::INFINITY || ss < f64::MIN_POSITIVE * truth.len() as f64 {
        // Multiply the residuals by 2^-512 or 2^512 before squaring.
        let factor = if ss == f64::INFINITY { f64::from_bits(511 << 52) } else { f64::from_bits(1535 << 52) };
        spread.error(pred, truth, factor) / spread.ss / factor / factor
    } else {
        ss / spread.ss
    };
    value.is_finite().then_some(value)
}

pub const RECOVERED: f64 = 1.1920928955078125e-7;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_reading_after_the_last_full_block_controls_the_score() {
        let mut y = [0.; 257];
        y[256] = 1.;
        let mut pred = [0.; 257];
        assert_eq!(fvu(&pred, &y), Some(257. / 256.));
        pred[256] = f64::NAN;
        assert_eq!(fvu(&pred, &y), None);
    }

    #[test]
    fn relative_only_checks_preserve_small_readings_next_to_large_ones() {
        let x = Mat::from_vec(2, 1, vec![f64::MAX, 0.]);
        assert!(!agrees(&Expr::sym(0), &Columns::new(&x), &[f64::MAX, 1e-200], 1e-9, 0.));
    }

    #[test]
    fn scores_require_complete_finite_pairs() {
        assert_eq!(fvu(&[], &[]), None);
        assert_eq!(fvu(&[0.], &[0., 1.]), None);
        assert_eq!(fvu(&[0., 1., 2.], &[0., 1.]), None);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(fvu(&[0., bad], &[0., 1.]), None);
            assert_eq!(fvu(&[0., 1.], &[0., bad]), None);
            assert_eq!(fvu(&[bad], &[bad]), None);
        }
        let x = Mat::from_vec(2, 1, vec![-1., 1.]);
        let invalid = Expr::sym(0).sqrt();
        assert!(matched(&invalid, "", &x, &[0., 1.]).is_none());
        assert!(!agrees(&invalid, &Columns::new(&x), &[0., 1.], 1e-8, 1e-11));
    }

    #[test]
    fn flat_targets_require_exact_predictions_including_zero() {
        let x = Mat::from_vec(2, 1, vec![1., 2.]);
        for v in [0., 1., f64::MAX] {
            let y = [v; 2];
            assert_eq!(fvu(&y, &y), Some(0.));
            assert!(matched(&Expr::float(v), "", &x, &y).is_some());
            assert_eq!(fvu(&[v.next_down(), v], &y), None);
            assert!(matched(&Expr::float(v.next_down()), "", &x, &y).is_none());
        }
    }

    #[test]
    fn variance_resolves_adjacent_readings_at_large_offsets() {
        for v in [1e-200f64, 2., 1e200] {
            // A constant endpoint misses by one step, while each target is
            // half a step from the true mean.
            assert_eq!(fvu(&[v, v], &[v.next_down(), v]), Some(2.));
        }
    }

    #[test]
    fn extreme_values_do_not_overflow_the_error_or_absolute_tolerance() {
        for v in [f64::MAX, f64::from_bits(1)] {
            let y = [-v, v];
            let cols = Columns::new(&Mat::from_vec(2, 1, vec![0., 0.]));
            assert_eq!(fvu(&[v, -v], &y), Some(4.));
            assert!(!agrees(&Expr::int(0), &cols, &y, 1e-8, 1e-11));
        }
        assert_eq!(fvu(&[1e154; 2], &[-1., 1.]), Some(1e308));
        assert_eq!(fvu(&[1.5e-162, 1.5e-162, 1.5e-162, 1.], &[0., 0., 0., 1.]), Some(f64::from_bits(2)));
    }

    #[test]
    fn matching_checks_both_total_error_and_each_reading() {
        let x = Mat::from_vec(3, 1, vec![-1., 1e-10, 1.]);
        assert!(matched(&Expr::sym(0), "", &x, &[-1., 0., 1.]).is_none());
        assert!(matched(&Expr::sym(0), "", &x, &[-1., 1.01e-10, 1.]).is_some());
        let x = Mat::from_vec(3, 1, vec![1., 1.0001, 1.0002]);
        assert!(matched(&Expr::sym(0), "", &x, &[1., 1.0001, 1.000200001]).is_none());
    }
}
