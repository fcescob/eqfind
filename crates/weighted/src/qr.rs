use crate::pymath::{FsumError, fsum, hypot};

pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let mut acc = 0.;
    for (a, b) in x.iter().zip(y) {
        acc += a * b;
    }
    acc
}

pub fn orthogonalize(vector: &[f64], basis: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let mut v = vector.to_vec();
    let mut coeff = vec![0.; basis.len()];
    for _ in 0..2 {
        for (c, u) in coeff.iter_mut().zip(basis) {
            let projection = dot(&v, u);
            *c += projection;
            for (a, b) in v.iter_mut().zip(u) {
                *a -= projection * b;
            }
        }
    }
    (v, coeff)
}

#[derive(Clone, Debug)]
pub struct LeastSquares {
    pub coefficients: Vec<f64>,
    pub residual: Vec<f64>,
    pub basis: Vec<Vec<f64>>,
}

pub fn least_squares(columns: &[&[f64]], y: &[f64], rtol: f64) -> Result<LeastSquares, FsumError> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    let mut upper: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    let mut retained = Vec::with_capacity(columns.len());
    for (i, col) in columns.iter().enumerate() {
        let (mut v, mut coeff) = orthogonalize(col, &basis);
        let size = hypot(&v);
        if size > rtol * hypot(col) {
            for a in &mut v {
                *a /= size;
            }
            basis.push(v);
            coeff.push(size);
            upper.push(coeff);
            retained.push(i);
        }
    }
    let (residual, projected) = orthogonalize(y, &basis);
    let mut coefficients = vec![0.; columns.len()];
    for i in (0..basis.len()).rev() {
        let known = fsum((i + 1..basis.len()).map(|j| upper[j][i] * coefficients[retained[j]]))?;
        coefficients[retained[i]] = (projected[i] - known) / upper[i][i];
    }
    Ok(LeastSquares { coefficients, residual, basis })
}
