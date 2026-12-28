#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod chart;
mod germ;
mod pencil;
mod structure;
mod support;

use std::fmt;

use eqfind_core::linalg::LinAlgError;
use eqfind_optimize::LsqError;

pub use chart::Law;
pub use structure::{Structure, learn};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    Auto,
    Invent,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    Value(&'static str),
    Arithmetic(&'static str),
    LinAlg(LinAlgError),
    LeastSquares(LsqError),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Value(message) | Failure::Arithmetic(message) => f.write_str(message),
            Failure::LinAlg(e) => e.fmt(f),
            Failure::LeastSquares(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Failure {}

impl From<LinAlgError> for Failure {
    fn from(e: LinAlgError) -> Failure {
        Failure::LinAlg(e)
    }
}
