use eqfind_core::Expr;

use crate::algebra::Move;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Kind {
    Demand,
    Merge,
    Induce,
}

#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Instruction {
    pub(crate) kind: Kind,
    pub(crate) operands: Vec<isize>,
    pub(crate) operation: String,
    pub(crate) term: Expr,
    pub(crate) rewrite: Option<Move>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Program {
    pub expression: Expr,
    pub method: String,
}
