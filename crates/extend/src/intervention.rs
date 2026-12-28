use eqfind_core::{Expr, Mat};
use eqfind_cross::{Recovery, ScatteredCross};
use eqfind_design::{error, predict};

use crate::Failure;
use crate::support::select;

pub(crate) enum Recovered {
    Chart(Box<ScatteredCross>),
    Program(Expr, String),
}

pub(crate) fn recover(x: &Mat, y: &[f64], tolerance: f64, prior: Option<&str>) -> Result<Option<Recovered>, Failure> {
    let folds = match eqfind_cross::recover(x, y, tolerance).map_err(Failure::from_error)? {
        Recovery::Verified(chart) => return Ok(Some(Recovered::Chart(chart))),
        Recovery::Unsplit | Recovery::Rejected => return Ok(None),
        Recovery::NoChart(folds) => folds,
    };
    let (support, readings) = (x.select_rows(&folds.fit), select(y, &folds.fit));
    let Some(expression) = eqfind_experiment::propose(&support, &readings, prior).map_err(Failure::from_error)? else {
        return Ok(None);
    };
    let text = expression.to_string();
    let Ok(values) = predict(&text, &support) else { return Ok(None) };
    if !(error(&values, &readings) <= tolerance) {
        return Ok(None);
    }
    let Ok(values) = predict(&text, &x.select_rows(&folds.veto)) else { return Ok(None) };
    if !(error(&values, &select(y, &folds.veto)) <= tolerance) {
        return Ok(None);
    }
    Ok(Some(Recovered::Program(expression, "intervene:program".to_owned())))
}
