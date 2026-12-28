#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod characters;
mod programs;
mod projective;
mod read;
mod sections;
mod support;

use std::fmt;

use eqfind_core::expr::ParseError;
use eqfind_core::linalg::{LinAlgError, all_finite};
use eqfind_core::{Expr, Mat};
use eqfind_design::error;
use eqfind_repair::{Value, Values, eval, spaces};

#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    Input,
    Syntax(ParseError),
    LinAlg(LinAlgError),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Input => f.write_str("expected a finite observation panel"),
            Failure::Syntax(e) => write!(f, "could not parse the prior: {e}"),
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

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Projective,
    Characters,
    Filtered,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Projective => "projective",
            Kind::Characters => "characters",
            Kind::Filtered => "filtered characters",
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Chart {
    Identity,
    Shift,
    Log1p,
    Exp,
    Expm1,
}

impl Chart {
    pub(crate) fn undo(self, v: &mut [f64]) {
        match self {
            Chart::Identity => {}
            Chart::Shift => v.iter_mut().for_each(|a| *a += 1.),
            Chart::Log1p => v.iter_mut().for_each(|a| *a = a.ln_1p()),
            Chart::Exp => v.iter_mut().for_each(|a| *a = a.exp()),
            Chart::Expm1 => v.iter_mut().for_each(|a| *a = a.exp_m1()),
        }
    }

    pub(crate) fn undo_expr(self, v: Expr) -> Expr {
        match self {
            Chart::Identity => v,
            Chart::Shift => Expr::sum([Expr::one(), v]),
            Chart::Log1p => Expr::sum([Expr::one(), v]).log(),
            Chart::Exp => v.exp(),
            Chart::Expm1 => v.exp() - 1,
        }
    }
}

pub(crate) struct Candidate<'a> {
    pub hole: usize,
    pub values: Vec<f64>,
    pub render: &'a dyn Fn() -> Option<Expr>,
    pub kind: Kind,
}

pub(crate) type Sink<'a> = &'a mut dyn FnMut(Candidate<'_>) -> bool;

pub fn propose(x: &Mat, y: &[f64], prior: Option<&str>, tolerance: f64) -> Result<Option<(Expr, String)>, Failure> {
    if x.rows() < 24 || y.len() != x.rows() || !x.is_finite() || !all_finite(y) {
        return Err(Failure::Input);
    }
    let names = Expr::inputs(x.cols());
    let guesses = programs::programs(prior)?;
    let (holes, donors) = spaces(x, y, &guesses);
    let mut best: Option<(Expr, Kind)> = None;
    let mut loss = tolerance;
    let mut sink = |candidate: Candidate<'_>| -> bool {
        let hole = &holes[candidate.hole];
        let mut z = candidate.values;
        hole.restore(&mut z, 0.);
        let miss = error(&z, y);
        if !(miss < loss) {
            return false;
        }
        let Some(rendered) = (candidate.render)() else {
            return false;
        };
        let expr = hole.restore_expr(rendered, 0.);
        let Ok(Value::Column(check)) = eval(&expr, &mut Values::new(x)) else {
            return false;
        };
        let score = error(&check, y);
        if score < loss {
            best = Some((expr, candidate.kind));
            loss = score;
            return score < 1e-12;
        }
        false
    };
    let _stopped = projective::projective(&holes, &donors, &mut sink)?
        || characters::characters(x, &names, &holes, &mut sink)?
        || sections::sections(x, &names, &holes, &mut sink)?;
    Ok(best.map(|(expr, kind)| (expr, kind.name().to_owned())))
}
