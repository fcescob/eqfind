#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod counterfactual;
mod dense;
mod peel;
mod product_fit;
mod race;
mod separator;
mod subspace;
mod support;

pub use counterfactual::{Counterfactual, Error, Method, Status, recover};
