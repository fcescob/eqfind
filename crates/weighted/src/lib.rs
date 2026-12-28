pub mod blas;
mod pymath;
mod qr;

use std::fmt;

use eqfind_core::Mat;
use eqfind_core::iter::combinations;
use eqfind_core::linalg::{max_abs, pairwise_sum, solve_mat};

pub use pymath::{FsumError, fsum, hypot};
pub use qr::{LeastSquares, dot, least_squares, orthogonalize};

const RANK_RTOL: f64 = 1e-10;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EstimateError {
    NonFinite,
    TooFewRows { rows: usize, coefficients: usize },
    Weights,
    UnknownRequired,
    TooManyOptional,
    Dependent,
    Singular,
    Sum(FsumError),
    UnitLeverage,
}

impl fmt::Display for EstimateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EstimateError::NonFinite => f.write_str("expected a finite design matrix and response vector"),
            EstimateError::TooFewRows { rows, coefficients } => {
                write!(f, "need more measurements than coefficients ({rows} rows, {coefficients} coefficients)")
            }
            EstimateError::Weights => f.write_str("weights must be finite and strictly positive"),
            EstimateError::UnknownRequired => f.write_str("unknown required column"),
            EstimateError::TooManyOptional => f.write_str("sparse search supports at most ten optional columns"),
            EstimateError::Dependent => f.write_str("columns are linearly dependent; remove redundant inputs or use sparse search"),
            EstimateError::Singular => f.write_str("Singular matrix"),
            EstimateError::Sum(e) => e.fmt(f),
            EstimateError::UnitLeverage => f.write_str("unit leverage prevents a deletion estimate"),
        }
    }
}

impl std::error::Error for EstimateError {}

impl From<FsumError> for EstimateError {
    fn from(e: FsumError) -> Self {
        EstimateError::Sum(e)
    }
}

#[derive(Clone, Debug)]
pub struct Estimate {
    pub columns: Vec<usize>,
    pub coefficients: Vec<f64>,
    pub errors: Vec<f64>,
    pub rss: f64,
    pub df: usize,
    pub leverage: Vec<f64>,
    pub influence: Mat,
    pub residual: Vec<f64>,
    pub examined: usize,
    pub delta_bic: Option<f64>,
}

impl Estimate {
    pub fn apply(&self, x: &Mat) -> Vec<f64> {
        if self.columns.is_empty() {
            return vec![0.; x.rows()];
        }
        x.select_cols(&self.columns).matvec(&self.coefficients)
    }

    pub fn hc3(&self) -> Result<Vec<f64>, EstimateError> {
        if self.leverage.iter().any(|&h| h >= 1.) {
            return Err(EstimateError::UnitLeverage);
        }
        let deleted: Vec<f64> = self.residual.iter().zip(&self.leverage).map(|(r, h)| r / (1. - h)).collect();
        Ok(self.influence.row_iter().map(|row| scaled_norm(row, &deleted)).collect())
    }
}

fn scaled_norm(row: &[f64], scale: &[f64]) -> f64 {
    let squares: Vec<f64> = row.iter().zip(scale).map(|(a, s)| (a * s) * (a * s)).collect();
    pairwise_sum(&squares).sqrt()
}

fn row_norm(row: &[f64]) -> f64 {
    let squares: Vec<f64> = row.iter().map(|a| a * a).collect();
    pairwise_sum(&squares).sqrt()
}

fn supports(d: usize, mandatory: &[usize]) -> Result<Vec<Vec<usize>>, EstimateError> {
    let options: Vec<usize> = (0..d).filter(|j| !mandatory.contains(j)).collect();
    if options.len() > 10 {
        return Err(EstimateError::TooManyOptional);
    }
    let mut required: Vec<usize> = mandatory.to_vec();
    required.sort_unstable();
    required.dedup();
    Ok((0..=options.len())
        .flat_map(|size| combinations(options.len(), size))
        .map(|subset| {
            let mut cols = required.clone();
            cols.extend(subset.iter().map(|&i| options[i]));
            cols.sort_unstable();
            cols
        })
        .collect())
}

pub fn estimate(x: &Mat, y: &[f64], weights: Option<&[f64]>, select: bool, mandatory: &[usize]) -> Result<Estimate, EstimateError> {
    let (n, d) = x.shape();
    if y.len() != n || !x.is_finite() || y.iter().any(|v| !v.is_finite()) {
        return Err(EstimateError::NonFinite);
    }
    if n <= d {
        return Err(EstimateError::TooFewRows { rows: n, coefficients: d });
    }
    let mut columns = x.columns();
    let mut response = y.to_vec();
    if let Some(w) = weights {
        if w.len() != n || w.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(EstimateError::Weights);
        }
        let root: Vec<f64> = w.iter().map(|v| v.sqrt()).collect();
        for col in &mut columns {
            for (a, s) in col.iter_mut().zip(&root) {
                *a *= s;
            }
        }
        for (a, s) in response.iter_mut().zip(&root) {
            *a *= s;
        }
    }
    if mandatory.iter().any(|&j| j >= d) {
        return Err(EstimateError::UnknownRequired);
    }
    let supports = if select { supports(d, mandatory)? } else { vec![(0..d).collect()] };
    let peak = max_abs(&response);
    let unit = if peak == 0. { 1. } else { peak };
    let normalized: Vec<f64> = response.iter().map(|v| v / unit).collect();
    let rows = n as f64;
    let floor = (blas::ddot(&normalized, &normalized) * (f64::EPSILON * f64::EPSILON) * rows).max(f64::MIN_POSITIVE);
    let mut best: Option<(f64, Vec<usize>, LeastSquares)> = None;
    let mut runner_up = f64::INFINITY;
    let mut examined = 0;
    for cols in supports {
        let design: Vec<&[f64]> = cols.iter().map(|&j| columns[j].as_slice()).collect();
        let fit = least_squares(&design, &normalized, RANK_RTOL)?;
        if fit.basis.len() != cols.len() {
            continue;
        }
        examined += 1;
        let misfit = blas::ddot(&fit.residual, &fit.residual);
        let bounded = if floor > misfit { floor } else { misfit };
        let cost = rows * (bounded / rows).ln() + cols.len() as f64 * rows.ln();
        if best.as_ref().is_none_or(|(least, ..)| cost < *least) {
            if let Some((least, ..)) = &best {
                runner_up = *least;
            }
            best = Some((cost, cols, fit));
        } else if cost < runner_up {
            runner_up = cost;
        }
    }
    let Some((cost, cols, fit)) = best else { return Err(EstimateError::Dependent) };
    let k = cols.len();
    let df = n - k;
    let influence = if k == 0 {
        Mat::zeros(0, n)
    } else {
        let q = Mat::from_rows(&fit.basis);
        let design = Mat::from_cols(&cols.iter().map(|&j| columns[j].as_slice()).collect::<Vec<_>>());
        solve_mat(&q.matmul(&design), &q).map_err(|_| EstimateError::Singular)?
    };
    let residual: Vec<f64> = fit.residual.iter().map(|v| v * unit).collect();
    let rss = blas::ddot(&residual, &residual);
    let noise = rss.sqrt() / (df as f64).sqrt();
    let errors: Vec<f64> = influence.row_iter().map(|row| row_norm(row) * noise).collect();
    let mut leverage = vec![0.; n];
    for (i, u) in fit.basis.iter().enumerate() {
        for (h, a) in leverage.iter_mut().zip(u) {
            *h = if i == 0 { a * a } else { *h + a * a };
        }
    }
    let coefficients: Vec<f64> = fit.coefficients.iter().map(|b| b * unit).collect();
    let delta_bic = runner_up.is_finite().then_some(runner_up - cost);
    Ok(Estimate { columns: cols, coefficients, errors, rss, df, leverage, influence, residual, examined, delta_bic })
}
