#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod curves;
mod gates;
mod kernel;
mod lapack;
mod panel;
mod radical;
mod student;
mod support;
mod waves;

use std::fmt;

use eqfind_core::linalg::{LinAlgError, all_finite, ptp};
use eqfind_core::{Expr, Mat};
use eqfind_npyrand::Generator;

use panel::{Panel, Reading};
use support::valid;

#[derive(Clone, Debug, PartialEq)]
pub enum Failure {
    Input,
    Student(String),
    Coefficient,
    NoTerms,
    LinAlg(LinAlgError),
    NoReading,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Input => f.write_str("expected finite X[n,d], y[n]"),
            Failure::Student(message) => write!(f, "invalid student formula: {message}"),
            Failure::Coefficient => f.write_str("a fitted coefficient is not a finite number"),
            Failure::NoTerms => f.write_str("no input can anchor a reading"),
            Failure::LinAlg(e) => e.fmt(f),
            Failure::NoReading => f.write_str("the response has no usable reading"),
        }
    }
}

impl std::error::Error for Failure {}

impl From<LinAlgError> for Failure {
    fn from(e: LinAlgError) -> Failure {
        Failure::LinAlg(e)
    }
}

pub fn propose(x: &Mat, y: &[f64], prior: Option<&str>) -> Result<Option<Expr>, Failure> {
    if y.len() != x.rows() || !x.is_finite() || !all_finite(y) {
        return Err(Failure::Input);
    }
    let (n, d) = x.shape();
    if n < 48 || !(1..=7).contains(&d) || !valid(y) || (0..d).any(|j| ptp(&x.col(j)) == 0.) || x.as_slice().iter().any(|v| v.abs() > 1e30) {
        return Ok(None);
    }
    let mut panel = Panel::new(x, y, prior)?;
    if panel.limit <= 1e-13 {
        return Ok(None);
    }
    let readings: Vec<Reading> = panel.readings()?.into_iter().filter(|f| valid(&f.t)).collect();
    search(&mut panel, &readings)?;
    Ok(panel.best)
}

fn search(panel: &mut Panel, readings: &[Reading]) -> Result<(), Failure> {
    if let Some(wave) = waves::waves(panel, readings)
        && wave.score < 0.16
    {
        waves::periodic(panel, &wave)?;
        if panel.limit < 1e-11 {
            return Ok(());
        }
    }
    let n = panel.y.len();
    let mut tests = Vec::new();
    let probes = Mat::from_vec(n, 8, Generator::new(41326).standard_normal_vec(n * 8));
    let mut broad = 0;
    let mut order: Vec<&Reading> = readings.iter().collect();
    order.sort_by_key(|f| f.transcendental());
    for f in order {
        let ids = panel.anchors(&f.t, false)?;
        radical::intervene(panel, f, &ids[..ids.len().min(5)], &mut tests, &probes)?;
        if panel.limit < 1e-11 {
            return Ok(());
        }
        if f.direct() && ids.iter().take(3).any(|&i| i >= panel.linear) {
            let inputs = panel.anchors(&f.t, true)?;
            radical::intervene(panel, f, &inputs[..inputs.len().min(3)], &mut tests, &probes)?;
        }
        if broad < 3
            && f.squared()
            && let Some(&extra) = ids.iter().find(|&&i| panel.linear <= i && i < panel.quad)
        {
            let wide: Vec<usize> = (1..panel.linear).chain([extra]).collect();
            radical::intervene(panel, f, &wide, &mut tests, &probes)?;
            broad += 1;
        }
        if panel.limit < 1e-11 {
            return Ok(());
        }
    }
    gates::gate_tests(panel, &tests)?;
    if panel.limit < 1e-11 {
        return Ok(());
    }
    let Some(first) = readings.first() else { return Err(Failure::NoReading) };
    curves::curves(panel, first)
}
