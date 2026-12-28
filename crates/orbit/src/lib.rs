#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod extend;
mod interior;
mod join;
mod kernel;
mod lambdify;
mod student;
mod support;
mod tape;
mod wave;

use std::fmt;

use eqfind_core::expr::ParseError;
use eqfind_core::linalg::{LinAlgError, all_finite, mean, ptp, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_repair::numeric::norm;

use crate::support::Value;

#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    Input,
    Syntax(ParseError),
    ZeroDivision,
    LinAlg(LinAlgError),
    Complex,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Input => f.write_str("expected finite X[n,d], y[n]"),
            Failure::Syntax(e) => write!(f, "could not parse the student: {e}"),
            Failure::ZeroDivision => f.write_str("float division by zero"),
            Failure::LinAlg(e) => e.fmt(f),
            Failure::Complex => f.write_str("Cannot convert complex to float"),
        }
    }
}

impl std::error::Error for Failure {}

pub(crate) fn value(expr: &Expr, columns: &Columns) -> Option<Vec<f64>> {
    match lambdify::lambdify(expr, columns) {
        Value::Column(values) if all_finite(&values) => Some(values),
        _ => None,
    }
}

struct Leader<'a> {
    columns: &'a Columns,
    y: &'a [f64],
    unit: f64,
    best: f64,
    winner: Option<Expr>,
    scratch: Vec<f64>,
}

impl Leader<'_> {
    fn loss(&mut self, values: &[f64]) -> f64 {
        self.scratch.clear();
        self.scratch.extend(values.iter().zip(self.y).map(|(v, y)| {
            let r = (v - y) / self.unit;
            r * r
        }));
        mean(&self.scratch)
    }

    fn offer(&mut self, expr: Expr) {
        if expr.has_special() {
            return;
        }
        if let Some(values) = value(&expr, self.columns) {
            let loss = self.loss(&values);
            if loss < self.best * (1. - 1e-9) {
                (self.best, self.winner) = (loss, Some(expr));
            }
        }
    }

    fn settled(&self) -> bool {
        self.best < 1e-20
    }
}

fn bypass<'p>(prefixes: &'p [wave::Prefix], y: &[f64]) -> Option<&'p wave::Prefix> {
    let mut base = None;
    let mut left = vec![0.; y.len()];
    let mut least = f64::NAN;
    for prefix in prefixes {
        left.iter_mut().zip(y.iter().zip(&prefix.total)).for_each(|(l, (y, v))| *l = y - v);
        let size = norm(&left);
        if base.is_none() || size < least {
            (base, least) = (Some(prefix), size);
        }
    }
    base
}

pub fn propose(x: &Mat, y: &[f64], prior: &str) -> Result<Option<Expr>, Failure> {
    if prior.is_empty() {
        return Ok(None);
    }
    if y.len() != x.rows() || !x.is_finite() || !all_finite(y) {
        return Err(Failure::Input);
    }
    let d = x.cols();
    if y.len() < 32 || !(1..=7).contains(&d) || ptp(y) == 0. {
        return Ok(None);
    }
    let (student, reader) = student::read(prior).map_err(Failure::Syntax)?;
    let free = student.free_symbols();
    if free.is_empty() || free.iter().any(|s| s.input().is_none_or(|i| i >= d)) {
        return Ok(None);
    }
    let symbols = Expr::inputs(d);
    let columns = Columns::new(x);
    let unit = std(y);
    let mut leader = Leader { columns: &columns, y, unit, best: f64::INFINITY, winner: None, scratch: Vec::with_capacity(y.len()) };
    if let Some(previous) = value(&student, &columns) {
        leader.best = leader.loss(&previous);
    }
    if leader.best < 1e-24 {
        return Ok(None);
    }

    let prefixes = wave::prefixes(&student, &reader, &columns, unit);
    if wave::wave(x, y, &symbols, &prefixes, &mut |expr| {
        leader.offer(expr);
        leader.settled()
    }) {
        return Ok(leader.winner);
    }
    let base = bypass(&prefixes, y);
    let mut left = vec![0.; y.len()];
    if let Some(prefix) = base {
        left.iter_mut().zip(y.iter().zip(&prefix.total)).for_each(|(l, (y, v))| *l = y - v);
        if let Some(candidate) = join::join(x, &symbols, &left, false) {
            leader.offer(&prefix.base + candidate);
            if leader.settled() {
                return Ok(leader.winner);
            }
        }
    }
    if student.count_ops() < 65
        && interior::interior(&student, &reader, x, &symbols, y, &mut |expr| {
            leader.offer(expr);
            leader.settled()
        })?
    {
        return Ok(leader.winner);
    }
    let mut seeds = vec![&student];
    if let Some(prefix) = base
        && prefix.base != student
    {
        seeds.push(&prefix.base);
    }
    for seed in seeds {
        if extend::repair(seed, &reader, x, &columns, y, &symbols, &mut |loss, expression| {
            if loss < leader.best {
                leader.offer(expression());
                return leader.settled();
            }
            false
        })? {
            return Ok(leader.winner);
        }
    }
    Ok(leader.winner)
}
