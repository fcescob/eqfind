#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod calibrate;
mod goal;
mod grow;
mod kernel;
mod lapack;
mod space;
mod support;

use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use eqfind_core::expr::parse;
use eqfind_core::linalg::{LinAlgError, all_finite, max_abs, mean, ptp};
use eqfind_core::{Expr, Mat};
use eqfind_design::valid;
use eqfind_repair::numeric::norm;
use eqfind_repair::{Value, Values, eval};

use calibrate::signature;
use goal::Goal;
use space::Space;
use support::{by_score, min_first};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    Value(String),
    Arithmetic(&'static str),
    LinAlg(LinAlgError),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Value(what) => write!(f, "value error: {what}"),
            Failure::Arithmetic(what) => write!(f, "arithmetic error: {what}"),
            Failure::LinAlg(e) => write!(f, "linear algebra failed: {e}"),
        }
    }
}

impl std::error::Error for Failure {}

impl From<LinAlgError> for Failure {
    fn from(e: LinAlgError) -> Failure {
        Failure::LinAlg(e)
    }
}

fn student(prior: Option<&str>) -> Result<Option<Expr>, Failure> {
    match prior {
        Some(text) if !text.is_empty() && text.chars().count() < 8000 => parse(text).map(Some).map_err(|e| Failure::Value(e.to_string())),
        _ => Ok(None),
    }
}

pub fn propose(x: &Mat, y: &[f64], prior: Option<&str>) -> Result<Option<Expr>, Failure> {
    let (n, d) = x.shape();
    if y.len() != n || !x.is_finite() || !all_finite(y) {
        return Err(Failure::Value("expected finite X[n,d], y[n]".into()));
    }
    let columns = x.columns();
    if n < 32 || !(1..=7).contains(&d) || !valid(y) || !columns.iter().all(|column| ptp(column) != 0.) {
        return Ok(None);
    }
    let symbols = Expr::inputs(d);
    let mut student = student(prior)?;
    if max_abs(x.as_slice()) > 1e75 {
        return Ok(None);
    }
    let center = mean(y);
    let unit = norm(&y.iter().map(|v| v - center).collect::<Vec<_>>());
    let mut best: Option<Expr> = None;
    let mut loss = 1.22e-4;
    let mut scratch = vec![0.; n];
    let mut distance = |value: &Value| -> f64 {
        match value {
            Value::Column(v) => scratch.iter_mut().zip(v.iter().zip(y)).for_each(|(out, (v, y))| *out = v - y),
            Value::Scalar(v) => scratch.iter_mut().zip(y).for_each(|(out, y)| *out = v - y),
        }
        norm(&scratch)
    };
    if let Some(formula) = &student {
        match eval(formula, &mut Values::new(x)) {
            Err(_) => student = None,
            Ok(previous) => {
                let finite = match &previous {
                    Value::Column(v) => all_finite(v),
                    Value::Scalar(v) => v.is_finite(),
                };
                if finite {
                    loss = min_first(loss, distance(&previous) / (10f64.sqrt() * unit));
                    if loss < 1e-13 {
                        return Ok(None);
                    }
                }
            }
        }
    }
    let space = Space::new(x, &symbols, student.as_ref())?;

    let mut offer = |expr: Expr, best: &mut Option<Expr>, loss: &mut f64| {
        if let Ok(value @ Value::Column(_)) = eval(&expr, &mut Values::new(x)) {
            let error = distance(&value) / unit;
            if error < *loss {
                *best = Some(expr);
                *loss = error;
            }
        }
    };

    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    let mut obligations: Vec<Rc<Goal>> = Vec::new();
    let mut sections: Vec<Rc<Goal>> = Vec::new();
    let mut frontier = goal::inputs(x, y, student.as_ref())?;
    for depth in 0..4 {
        let mut charts: Vec<Rc<Goal>> = Vec::new();
        for root in &frontier {
            if !valid(&root.t) {
                continue;
            }
            for g in goal::charts(root, x, &symbols)? {
                if !valid(&g.t) {
                    continue;
                }
                let Some(key) = signature(&g.t) else {
                    continue;
                };
                if seen.insert(key) {
                    charts.push(g.clone());
                    obligations.push(g);
                }
            }
        }
        if charts.is_empty() {
            break;
        }
        let mut queue: Vec<(f64, Rc<Goal>)> = Vec::new();
        for multiplicative in [false, true] {
            let stopped = grow::grow(&space, &charts, multiplicative, &mut |score, child, terminal| {
                if terminal {
                    offer(child.lift.apply(Expr::zero(), &space, &symbols)?, &mut best, &mut loss);
                    if loss < 1e-11 {
                        return Ok(true);
                    }
                } else if valid(&child.t) {
                    let child = Rc::new(child);
                    if depth < 2 && child.cost <= 4. {
                        sections.push(child.clone());
                    }
                    queue.push((score, child));
                }
                Ok(false)
            })?;
            if stopped {
                return Ok(best);
            }
        }
        queue.sort_by(|a, b| by_score(a.0, b.0));
        frontier = Vec::new();
        let mut keys: Vec<Vec<i64>> = Vec::new();
        for (_, g) in queue {
            let Some(key) = signature(&g.t) else {
                continue;
            };
            if seen.contains(&key) || keys.contains(&key) {
                continue;
            }
            keys.push(key);
            frontier.push(g);
            if frontier.len() >= 8 {
                break;
            }
        }
    }
    calibrate::calibrate(x, &symbols, &space, &obligations, &sections, &mut |expr| {
        offer(expr, &mut best, &mut loss);
        loss < 1e-11
    })?;
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> (Mat, Vec<f64>) {
        let x = Mat::from_fn(40, 2, |i, j| if j == 0 { 0.5 + 0.0625 * (i * 7 % 40) as f64 } else { 1. + 0.125 * (i * 11 % 40) as f64 });
        let y = x.row_iter().map(|row| 2. * row[0] * row[1] + 3.).collect();
        (x, y)
    }

    #[test]
    fn an_exact_section_is_returned_as_it_prints() {
        let (x, y) = table();
        assert_eq!(propose(&x, &y, None).unwrap().unwrap().to_string(), "2*x0*x1 + 3");
        assert_eq!(propose(&x, &y, Some("2*x0*x1 + 3")).unwrap(), None);
        assert_eq!(propose(&x, &y, Some("2*x0*x1")).unwrap().unwrap().to_string(), "2*x0*x1 + 3");
    }

    #[test]
    fn tables_outside_the_search_are_declined_or_refused() {
        let (x, y) = table();
        let rows: Vec<usize> = (0..31).collect();
        assert_eq!(propose(&x.select_rows(&rows), &y[..31], None).unwrap(), None, "fewer than 32 readings");
        let constant = Mat::from_fn(40, 2, |i, j| if j == 0 { 1.5 } else { x[(i, 1)] });
        assert_eq!(propose(&constant, &y, None).unwrap(), None, "an input that does not vary");
        assert_eq!(propose(&x, &[7.; 40], None).unwrap(), None, "a response that does not vary");
        let wide = Mat::from_fn(40, 8, |i, j| x[(i, j % 2)] + j as f64);
        assert_eq!(propose(&wide, &y, None).unwrap(), None, "more than seven inputs");
        let huge = Mat::from_fn(40, 2, |i, j| x[(i, j)] * if j == 0 { 1e76 } else { 1. });
        assert_eq!(propose(&huge, &y, None).unwrap(), None, "readings beyond 1e75");
        assert!(matches!(propose(&x, &y[..39], None), Err(Failure::Value(_))), "one response per reading");
        let mut broken = y.clone();
        broken[3] = f64::NAN;
        assert!(matches!(propose(&x, &broken, None), Err(Failure::Value(_))), "a reading that is not finite");
    }

    #[test]
    fn a_prior_is_read_as_a_formula_or_not_at_all() {
        let (x, y) = table();
        assert!(matches!(propose(&x, &y, Some("2*x0*(")), Err(Failure::Value(_))), "text that is no formula");
        let long = format!("2*x0*x1{}", " + 0".repeat(2000));
        for prior in ["", long.as_str(), "x5 + 1"] {
            assert_eq!(propose(&x, &y, Some(prior)).unwrap().unwrap().to_string(), "2*x0*x1 + 3", "prior {:?}", &prior[..prior.len().min(12)]);
        }
    }
}
