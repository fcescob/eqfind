mod gates;

use std::fmt;

use eqfind_core::expr::parse;
use eqfind_core::linalg::{mean, norm};
use eqfind_core::{Expr, Mat, values};
use eqfind_npyrand::Generator;

pub use gates::{Gate, gates, sheet, valid};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PredictError {
    Syntax(String),
    Complex,
}

impl fmt::Display for PredictError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PredictError::Syntax(message) => write!(f, "invalid formula: {message}"),
            PredictError::Complex => f.write_str("complex prediction"),
        }
    }
}

impl std::error::Error for PredictError {}

pub fn predict(text: &str, x: &Mat) -> Result<Vec<f64>, PredictError> {
    let expression = parse(text).map_err(|e| PredictError::Syntax(e.to_string()))?;
    evaluate(&expression, x)
}

pub fn evaluate(expression: &Expr, x: &Mat) -> Result<Vec<f64>, PredictError> {
    if expression.has_special() {
        return Err(PredictError::Complex);
    }
    Ok(values(expression, x))
}

pub fn partitions(n: usize) -> (Vec<usize>, Vec<usize>) {
    let mut order = Generator::new(8561).permutation(n);
    let veto = order.split_off(4 * n / 5);
    (order, veto)
}

pub fn error(pred: &[f64], y: &[f64]) -> f64 {
    let unit = y.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(f64::MIN_POSITIVE);
    let t: Vec<f64> = y.iter().map(|v| v / unit).collect();
    let center = mean(&t);
    let spread = norm(&t.iter().map(|v| v - center).collect::<Vec<_>>());
    let miss = norm(&t.iter().zip(pred).map(|(t, p)| t - p / unit).collect::<Vec<_>>());
    if spread != 0.0 {
        miss / spread
    } else if miss == 0.0 {
        0.0
    } else {
        f64::INFINITY
    }
}
