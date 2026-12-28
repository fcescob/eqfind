use eqfind_core::Mat;
use eqfind_core::linalg::ptp;
use eqfind_design::{error, partitions};

use crate::chart::Law;
use crate::germ::induce;
use crate::pencil::fit_chart;
use crate::{Coordinates, Failure};

#[derive(Clone, Debug)]
pub struct Structure {
    laws: Vec<Law>,
}

impl Structure {
    pub fn laws(&self) -> &[Law] {
        &self.laws
    }
}

type Veto = (Mat, Vec<f64>);

fn panel(x: &Mat, y: &[f64], minimum: usize) -> Result<(Mat, Veto), Failure> {
    if x.rows() < minimum || x.cols() != 2 || y.len() != x.rows() || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return Err(Failure::Value("expected at least 12 finite rows with 2 operands"));
    }
    let (fit, veto) = partitions(y.len());
    let triples = Mat::from_fn(fit.len(), 3, |i, j| if j < 2 { x[(fit[i], j)] } else { y[fit[i]] });
    Ok((triples, (x.select_rows(&veto), veto.iter().map(|&i| y[i]).collect())))
}

fn validate(laws: Vec<Law>, vetoes: &[Veto], tolerance: f64) -> Option<Structure> {
    for (law, (x, y)) in laws.iter().zip(vetoes) {
        let Ok(predicted) = law.apply(&x.col(0), &x.col(1)) else { return None };
        if !(error(&predicted, y) <= tolerance) {
            return None;
        }
    }
    Some(Structure { laws })
}

pub fn learn(tasks: &[(Mat, Vec<f64>)], degree: usize, tolerance: f64, coordinates: Coordinates) -> Result<Option<Structure>, Failure> {
    if !(1..=7).contains(&degree) || !(0. < tolerance && tolerance < 1.) {
        return Err(Failure::Value("expected degree in 1..7 and a relative tolerance in (0,1)"));
    }
    let (data, vetoes): (Vec<Mat>, Vec<Veto>) = tasks.iter().map(|(x, y)| panel(x, y, 12)).collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
    if data.is_empty() {
        return Err(Failure::Value("expected at least one operation"));
    }
    if data.iter().any(|a| (0..3).any(|j| ptp(&a.col(j)) == 0.)) {
        return Ok(None);
    }
    if coordinates != Coordinates::Invent
        && let Some(laws) = fit_chart(&data, degree, tolerance)?
    {
        return Ok(validate(laws, &vetoes, tolerance));
    }
    if let Some(laws) = induce(&data, tolerance)? {
        return Ok(validate(laws, &vetoes, tolerance));
    }
    Ok(None)
}
