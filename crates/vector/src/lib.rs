#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod blocks;
mod support;
pub mod vector;
pub mod virtual_state;

pub use vector::{Diagnostics, Error, VectorState};
