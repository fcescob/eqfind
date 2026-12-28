#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod basis;
mod edits;
mod hole;
pub mod numeric;
mod policy;
mod search;
mod space;
mod values;

use std::fmt;

use eqfind_core::linalg::{LinAlgError, all_finite, ptp};
use eqfind_core::{Expr, Mat};
use eqfind_native::Program;
use eqfind_native::fit::{self, FitError};
use eqfind_optimize::LsqError;

pub use hole::{Hole, Mode, Path, holes};
pub use space::{Donor, Source, spaces};
pub use values::{Column, Value, Values, eval};

pub const LIMIT: usize = 8;
const BUDGETS: [usize; 2] = [72, 36];

#[derive(Debug)]
pub enum Error {
    Input,
    Native(FitError),
    Fit(LsqError),
    LinAlg(LinAlgError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Input => f.write_str("expected finite X[n,d], y[n]"),
            Error::Native(e) => e.fmt(f),
            Error::Fit(e) => e.fmt(f),
            Error::LinAlg(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<LinAlgError> for Error {
    fn from(e: LinAlgError) -> Error {
        Error::LinAlg(e)
    }
}

pub fn propose(x: &Mat, y: &[f64], seeds: &[Expr], programs: &[Program], limit: usize) -> Result<Vec<Expr>, Error> {
    if y.len() != x.rows() || !x.is_finite() || !all_finite(y) {
        return Err(Error::Input);
    }
    if limit == 0 || y.len() < 12 || ptp(y) == 0. {
        return Ok(Vec::new());
    }
    let mut guesses: Vec<Expr> = seeds.iter().take(20).cloned().collect();
    let raw = &programs[..programs.len().min(80)];
    if !raw.is_empty() {
        guesses.extend(fit::fit(x, y, raw, fit::SEED, 6).map_err(Error::Native)?);
    }
    let mut models = search::search(x, y, &guesses, BUDGETS[0], limit)?;
    let best = models.iter().map(|m| m.1).fold(f64::INFINITY, f64::min);
    if !models.is_empty() && 1e-11 < best && best < 0.8 {
        let leaders: Vec<Expr> = models.iter().take(2).map(|m| m.0.clone()).collect();
        for (e, actual) in search::search(x, y, &leaders, BUDGETS[1], limit)? {
            match models.iter_mut().find(|m| m.0 == e) {
                Some(known) => known.1 = actual,
                None => models.push((e, actual)),
            }
        }
    }
    models.sort_by(|a, b| a.1.total_cmp(&b.1));
    Ok(models.into_iter().take(limit).map(|m| m.0).collect())
}
