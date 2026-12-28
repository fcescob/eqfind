#![allow(clippy::needless_range_loop, clippy::type_complexity)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::fmt;

use eqfind_core::linalg::LinAlgError;

mod kernel;
pub mod phase_solve;
pub mod scale_sum;
pub mod similarity;
pub mod singular;
mod support;
mod terms;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseError {
    LinAlg(LinAlgError),
    Arithmetic(&'static str),
    Value(&'static str),
}

impl fmt::Display for PhaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LinAlg(e) => write!(f, "linear algebra failed: {e}"),
            Self::Arithmetic(what) => write!(f, "arithmetic error: {what}"),
            Self::Value(what) => write!(f, "value error: {what}"),
        }
    }
}

impl std::error::Error for PhaseError {}

impl From<LinAlgError> for PhaseError {
    fn from(e: LinAlgError) -> Self {
        Self::LinAlg(e)
    }
}

impl PhaseError {
    pub(crate) fn not_finite(x: f64) -> PhaseError {
        if x.is_nan() { PhaseError::Value("cannot convert float NaN to integer") } else { PhaseError::Arithmetic("cannot convert float infinity to integer") }
    }
}
