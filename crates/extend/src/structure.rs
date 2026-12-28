use eqfind_core::linalg::ptp;
use eqfind_core::{Expr, Mat};
use eqfind_design::{error, partitions, predict};

use crate::support::select;
use crate::{Failure, finite_table};

const SETTLED: f64 = 1e-12;

#[derive(Default)]
pub(crate) struct Growth(Option<(Option<String>, Grown)>);

type Grown = Result<Option<Expr>, eqfind_growth::Failure>;

impl Growth {
    fn of(&mut self, x: &Mat, y: &[f64], prior: Option<&str>) -> Grown {
        match &self.0 {
            Some((student, grown)) if student.as_deref() == prior => grown.clone(),
            _ => {
                let grown = eqfind_growth::propose(x, y, prior);
                self.0 = Some((prior.map(str::to_owned), grown.clone()));
                grown
            }
        }
    }
}

pub(crate) fn repair_with(
    x: &Mat,
    y: &[f64],
    prior: Option<&str>,
    tolerance: f64,
    growth_only: bool,
    growth: &mut Growth,
) -> Result<Option<(Expr, String)>, Failure> {
    let d = x.cols();
    if !(1..=10).contains(&d) || !(0.0 < tolerance && tolerance < 1.0) {
        return Err(Failure::new("expected 1..10 inputs and tolerance in (0,1)"));
    }
    finite_table(x, y)?;
    if x.rows() < 24 {
        return Err(Failure::new(format!("expected at least 24 finite rows with {d} operands")));
    }
    let (fit, veto) = partitions(y.len());
    let (s, t) = (x.select_rows(&fit), select(y, &fit));
    if s.rows() < 24 || ptp(&t) == 0.0 || (0..d).any(|j| ptp(&s.col(j)) == 0.0) {
        return Ok(None);
    }
    let student = prior.filter(|text| !text.is_empty());
    let mut best: Option<(f64, Expr, String, String)> = None;
    let mut judge = |expression: Expr, method: String| {
        let text = expression.to_string();
        let Ok(values) = predict(&text, &s) else { return false };
        let loss = error(&values, &t);
        if loss <= tolerance && best.as_ref().is_none_or(|(least, ..)| loss < *least) {
            best = Some((loss, expression, method, text));
            return loss <= SETTLED;
        }
        false
    };
    let mut settled = false;
    if !growth_only && let Some((expression, method)) = eqfind_characters::propose(&s, &t, prior, tolerance).map_err(Failure::from_error)? {
        settled = judge(expression, method);
    }
    if !settled
        && !growth_only
        && let Some(text) = student
        && let Some(expression) = eqfind_orbit::propose(&s, &t, text).map_err(Failure::from_error)?
    {
        settled = judge(expression, "orbit".to_owned());
    }
    if !settled && let Some(expression) = growth.of(&s, &t, prior).map_err(Failure::from_error)? {
        judge(expression, "growth".to_owned());
    }
    let Some((_, expression, method, text)) = best else { return Ok(None) };
    let z = x.select_rows(&veto);
    let Ok(values) = predict(&text, &z) else { return Ok(None) };
    if !(error(&values, &select(y, &veto)) <= tolerance) {
        return Ok(None);
    }
    Ok(Some((expression, format!("structure:{method}"))))
}
