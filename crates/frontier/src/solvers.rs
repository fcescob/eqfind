use eqfind_core::{Expr, Mat};
use eqfind_native::Program;
use eqfind_native::fragments::{EvalError, Forest};

pub(crate) fn quotient(x: &Mat, y: &[f64], programs: &[Program], sink: &mut dyn FnMut(Expr) -> bool) -> Result<bool, EvalError> {
    Forest::new(x, y, programs).equations(512, sink)
}

pub(crate) use eqfind_native::fit::fit as native;
pub(crate) use eqfind_phase::phase_solve::{propose as phase, solve_inner};
pub(crate) use eqfind_phase::scale_sum::propose as scale_sum;
pub(crate) use eqfind_phase::similarity::propose as similarity;
pub(crate) use eqfind_phase::singular::propose as singular;
pub(crate) use eqfind_pursuit::propose as project;
pub(crate) use eqfind_reactor::refine;
pub(crate) use eqfind_repair::propose as repair;
