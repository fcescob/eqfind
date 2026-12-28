#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod chart;
mod chebyshev;
mod design;
mod learn;
mod support;

use std::fmt;

use eqfind_core::linalg::LinAlgError;

pub use chart::ScatteredCross;
pub use design::{Folds, Recovery, recover};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    Value(&'static str),
    LinAlg(LinAlgError),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Value(message) => f.write_str(message),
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
