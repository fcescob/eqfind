#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod branch;
mod demand;
mod frontier;
mod intervene;
mod ordered;
mod resolve;
mod solvers;
mod support;
mod tournament;
mod unwrap;

use std::fmt;

use eqfind_core::linalg::LinAlgError;

pub use frontier::{Policy, Proposer, Request, extend_with, pursue};

#[derive(Debug)]
pub enum Error {
    Refine(eqfind_reactor::RefineError),
    Fit(eqfind_native::fit::FitError),
    Compose(eqfind_native::fragments::EvalError),
    Repair(eqfind_repair::Error),
    Phase(eqfind_phase::PhaseError),
    Pursuit(eqfind_pursuit::PursuitError),
    LinAlg(LinAlgError),
    NoInputs,
    Proposer(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Refine(e) => write!(f, "local evolution: {e}"),
            Error::Fit(e) => write!(f, "native fit: {e}"),
            Error::Compose(e) => write!(f, "view composition: {e}"),
            Error::Repair(e) => write!(f, "repair: {e}"),
            Error::Phase(e) => write!(f, "phase solvers: {e}"),
            Error::Pursuit(e) => write!(f, "sparse pursuit: {e}"),
            Error::LinAlg(e) => write!(f, "linear algebra: {e}"),
            Error::NoInputs => f.write_str("attempt to get argmax of an empty sequence"),
            Error::Proposer(e) => write!(f, "proposer: {e}"),
        }
    }
}

impl std::error::Error for Error {}

macro_rules! from {
    ($($variant:ident: $source:ty),* $(,)?) => {$(
        impl From<$source> for Error {
            fn from(e: $source) -> Error {
                Error::$variant(e)
            }
        }
    )*};
}

from! {
    Refine: eqfind_reactor::RefineError,
    Fit: eqfind_native::fit::FitError,
    Compose: eqfind_native::fragments::EvalError,
    Repair: eqfind_repair::Error,
    Phase: eqfind_phase::PhaseError,
    Pursuit: eqfind_pursuit::PursuitError,
    LinAlg: LinAlgError,
}
