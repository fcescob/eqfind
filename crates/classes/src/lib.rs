#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod channels;
mod kernel;
mod order;
mod panel;
mod pencil;
mod strata;
mod support;
mod waves;

use std::fmt;

use eqfind_core::linalg::{LinAlgError, all_finite, max_abs, ptp};
use eqfind_core::{Expr, Mat};

use panel::Panel;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Value(&'static str),
    Arithmetic(&'static str),
    LinAlg(LinAlgError),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Value(message) | Failure::Arithmetic(message) => f.write_str(message),
            Failure::LinAlg(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Failure {}

impl From<LinAlgError> for Failure {
    fn from(e: LinAlgError) -> Failure {
        Failure::LinAlg(e)
    }
}

pub fn propose(x: &Mat, y: &[f64], prior: Option<&str>) -> Result<Option<Expr>, Failure> {
    if y.len() != x.rows() || !x.is_finite() || !all_finite(y) {
        return Err(Failure::Value("expected finite X[n,d], y[n]"));
    }
    let (n, d) = x.shape();
    if n < 48 || !(1..=7).contains(&d) || !support::valid(y) || (0..d).any(|j| ptp(&x.col(j)) == 0.) || max_abs(x.as_slice()) > 1e30 {
        return Ok(None);
    }
    let mut panel = Panel::new(x, y, prior)?;
    search(&mut panel).map(|()| panel.best)
}

fn search(panel: &mut Panel) -> Result<(), Failure> {
    if panel.limit <= 1e-13 {
        return Ok(());
    }
    if let Some(wave) = waves::waves(panel)? {
        waves::phase(panel, &wave)?;
        if panel.limit < 1e-11 {
            return Ok(());
        }
    }
    strata::strata(panel)?;
    if panel.limit < 1e-11 {
        return Ok(());
    }
    for (f, h, anchor) in panel.pencils.clone() {
        pencil::pencil(panel, &f, &h, &anchor)?;
        if panel.limit < 1e-11 {
            return Ok(());
        }
    }
    channels::channels(panel)
}
