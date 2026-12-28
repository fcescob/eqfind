#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod chain;
mod class_repair;
mod intervention;
mod structure;
mod support;

use std::fmt;

use eqfind_core::Mat;

pub use chain::{Decision, Model, Stage, Status, Submission, extend};

#[derive(Clone, Debug, PartialEq, Eq)]
struct Failure(String);

impl Failure {
    fn new(what: impl Into<String>) -> Failure {
        Failure(what.into())
    }

    fn from_error(error: impl fmt::Display) -> Failure {
        Failure(error.to_string())
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn finite_table(x: &Mat, y: &[f64]) -> Result<(), Failure> {
    if y.len() == x.rows() && x.is_finite() && y.iter().all(|v| v.is_finite()) { Ok(()) } else { Err(Failure::new("expected finite X[n,d], y[n]")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: usize) -> (Mat, Vec<f64>) {
        let x = Mat::from_fn(rows, 2, |i, j| 0.3 + ((7 * i + 13 * j) % 101) as f64 * 0.017 + i as f64 * 1e-3);
        let y = x.row_iter().map(|r| (r[0] * r[1]).sin() + r[0]).collect();
        (x, y)
    }

    #[test]
    fn a_settled_student_is_left_alone() {
        let (x, y) = table(64);
        let decisions = extend(&x, &y, Some("x0 + sin(x0*x1)"), Some(1e-20));
        assert_eq!(decisions.iter().map(|d| d.stage).collect::<Vec<_>>(), Stage::ORDER);
        assert!(decisions.iter().all(|d| matches!(d.status, Status::Resolved)));
    }

    #[test]
    fn nothing_is_proposed_for_a_table_that_does_not_vary() {
        let (x, y) = table(64);
        let flat = vec![2.5; 64];
        assert!(extend(&x, &flat, Some("5/2"), Some(1e-3)).iter().all(|d| matches!(d.status, Status::Degenerate)));
        let frozen = Mat::from_fn(64, 2, |i, j| if j == 0 { 1.0 } else { x[(i, 1)] });
        assert!(extend(&frozen, &y, None, None).iter().all(|d| matches!(d.status, Status::Degenerate)));
    }

    #[test]
    fn tables_and_tolerances_out_of_range_are_refused() {
        let (x, y) = table(64);
        for tolerance in [0.0, 1.0, 1.5, f64::NAN] {
            assert!(structure::repair_with(&x, &y, None, tolerance, false, &mut structure::Growth::default()).is_err(), "repair at {tolerance}");
            assert!(class_repair::recover(&x, &y, tolerance, None).is_err(), "class repair at {tolerance}");
            assert!(intervention::recover(&x, &y, tolerance, None).is_err(), "intervention at {tolerance}");
        }
        let (short, readings) = table(23);
        assert!(structure::repair_with(&short, &readings, None, 1e-4, false, &mut structure::Growth::default()).is_err());
        let mut broken = y.clone();
        broken[5] = f64::INFINITY;
        assert!(structure::repair_with(&x, &broken, None, 1e-4, false, &mut structure::Growth::default()).is_err());
        assert!(class_repair::recover(&x, &broken, 1e-4, None).is_err());
        assert!(intervention::recover(&x, &broken, 1e-4, None).is_err());
    }

    #[test]
    fn too_few_distinct_rows_or_contradictory_ones_are_not_attempted() {
        let (x, y) = table(59);
        assert!(class_repair::recover(&x, &y, 1e-4, Some("x0")).unwrap().is_none());
        let (x, y) = table(99);
        assert!(intervention::recover(&x, &y, 1e-4, Some("x0")).unwrap().is_none());
        let (x, mut y) = table(120);
        let doubled = Mat::from_fn(240, 2, |i, j| x[(i % 120, j)]);
        y.extend_from_within(..);
        y[130] += 1e-3;
        assert!(class_repair::recover(&doubled, &y, 1e-4, None).unwrap().is_none());
        assert!(intervention::recover(&doubled, &y, 1e-4, None).unwrap().is_none());
    }
}
