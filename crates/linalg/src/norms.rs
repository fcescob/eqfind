use crate::error::LinAlgError;
use crate::mat::{Mat, norm, pairwise_sum};
use crate::svd::svdvals;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormOrd {
    Fro,
    Nuc,
    One,
    NegOne,
    Two,
    NegTwo,
    Inf,
    NegInf,
    Zero,
    P(f64),
}

fn abs_sum(x: &[f64]) -> f64 {
    let magnitudes: Vec<f64> = x.iter().map(|v| v.abs()).collect();
    pairwise_sum(&magnitudes)
}

fn p_norm(x: &[f64], p: f64) -> f64 {
    let powers: Vec<f64> = x.iter().map(|v| v.abs().powf(p)).collect();
    pairwise_sum(&powers).powf(1. / p)
}

pub fn vector_norm(x: &[f64], ord: NormOrd) -> f64 {
    match ord {
        NormOrd::Fro | NormOrd::Two => norm(x),
        NormOrd::One => abs_sum(x),
        NormOrd::Inf => x.iter().fold(0., |m: f64, v| if v.abs() > m || v.is_nan() { v.abs() } else { m }),
        NormOrd::NegInf => x.iter().fold(f64::INFINITY, |m: f64, v| if v.abs() < m || v.is_nan() { v.abs() } else { m }),
        NormOrd::Zero => x.iter().filter(|&&v| v != 0.).count() as f64,
        NormOrd::NegOne => p_norm(x, -1.),
        NormOrd::NegTwo => p_norm(x, -2.),
        NormOrd::P(p) => p_norm(x, p),
        NormOrd::Nuc => f64::NAN,
    }
}

pub fn matrix_norm(a: &Mat, ord: NormOrd) -> Result<f64, LinAlgError> {
    let col_sums = || {
        let mut sums = vec![0.; a.cols()];
        for row in a.row_iter() {
            sums.iter_mut().zip(row).for_each(|(s, v)| *s += v.abs());
        }
        sums
    };
    let row_sums = || a.row_iter().map(abs_sum).collect::<Vec<f64>>();
    let largest = |v: Vec<f64>| v.into_iter().fold(f64::NEG_INFINITY, |m, s| if s > m || s.is_nan() { s } else { m });
    let smallest = |v: Vec<f64>| v.into_iter().fold(f64::INFINITY, |m, s| if s < m || s.is_nan() { s } else { m });
    Ok(match ord {
        NormOrd::Fro => a.norm(),
        NormOrd::One => largest(col_sums()),
        NormOrd::NegOne => smallest(col_sums()),
        NormOrd::Inf => largest(row_sums()),
        NormOrd::NegInf => smallest(row_sums()),
        NormOrd::Two => largest(svdvals(a)?),
        NormOrd::NegTwo => smallest(svdvals(a)?),
        NormOrd::Nuc => pairwise_sum(&svdvals(a)?),
        NormOrd::Zero | NormOrd::P(_) => return Err(LinAlgError::Shape),
    })
}
