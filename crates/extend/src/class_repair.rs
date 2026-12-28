use eqfind_core::{Expr, Mat};
use eqfind_design::{error, partitions, predict};

use crate::support::{distinct, select};
use crate::{Failure, finite_table};

const ROWS: usize = 60;

pub(crate) fn recover(x: &Mat, y: &[f64], tolerance: f64, prior: Option<&str>) -> Result<Option<(Expr, String)>, Failure> {
    if !(0.0 < tolerance && tolerance < 1.0) {
        return Err(Failure::new("expected real observations and a small positive tolerance"));
    }
    finite_table(x, y)?;
    let Some(first) = distinct(x, y).filter(|first| first.len() >= ROWS) else {
        return Ok(None);
    };
    let (fit, veto) = partitions(first.len());
    let train: Vec<usize> = fit.iter().map(|&k| first[k]).collect();
    let held: Vec<usize> = veto.iter().map(|&k| first[k]).collect();
    let Ok(Some(expression)) = eqfind_classes::propose(&x.select_rows(&train), &select(y, &train), prior) else {
        return Ok(None);
    };
    let Ok(values) = predict(&expression.to_string(), x) else {
        return Ok(None);
    };
    let fit_error = error(&select(&values, &train), &select(y, &train));
    let audit_error = error(&select(&values, &held), &select(y, &held));
    let worst = if audit_error > fit_error { audit_error } else { fit_error };
    if !(worst <= tolerance) || values.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    Ok(Some((expression, "class:extension".to_owned())))
}
