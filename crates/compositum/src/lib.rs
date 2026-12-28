mod base;
mod bases;
mod chart;
mod frontier;
mod render;
mod search;
mod support;
mod tanh;

use eqfind_core::linalg::{mean, ptp, std};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;

use crate::base::Abort;
use crate::bases::bases;
use crate::render::Panel;
use crate::search::search;

#[derive(Clone, Debug)]
pub struct Witness {
    pub expression: Expr,
    pub method: String,
}

fn towers(x: &Mat, y: &[f64], deep: bool) -> Vec<Witness> {
    let (n, d) = x.shape();
    if !(1..=7).contains(&d) || n < 64 || y.len() != n || !x.is_finite() || y.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let train = Generator::new(7053).choice(n, 384.min(4 * n / 5), false);
    let data = x.select_rows(&train);
    let mut target: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    let (center, spread) = (mean(&target), std(&target));
    if !(0. < spread && spread < f64::INFINITY) || !(0..d).all(|j| ptp(&data.col(j)) > 0.) {
        return Vec::new();
    }
    let size = spread * (train.len() as f64).sqrt();
    target.iter_mut().for_each(|v| *v = (*v - center) / size);
    let panel = Panel { columns: Columns::new(x), y, train: &train, spread };
    let mut found = None;
    let mut tried = 0;
    let outcome: Result<bool, Abort> = bases(&data, &target, deep, &mut |base| {
        found = search(&panel, &base, &target, center, size, deep)?;
        tried += 1;
        Ok(found.is_some() || (!deep && tried == 2))
    });
    match outcome {
        Ok(_) => found.unwrap_or_default(),
        Err(Abort) => Vec::new(),
    }
}

pub fn learn(x: &Mat, y: &[f64]) -> Vec<Witness> {
    towers(x, y, true)
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    towers(x, y, false).into_iter().map(|w| w.expression).collect()
}
