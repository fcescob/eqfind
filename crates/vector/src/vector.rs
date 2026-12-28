use std::fmt;
use std::sync::OnceLock;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{LinAlgError, median, qr_complete, qr_pivot_r, solve_mat, svd, svd_full};
use eqfind_core::{Columns, Expr, Mat, Program};

use crate::support::{max_nan, min_nan, norm_last, tail_columns};

pub(crate) type Word = Vec<usize>;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Invalid(&'static str),
    LinAlg(LinAlgError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(message) => f.write_str(message),
            Error::LinAlg(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<LinAlgError> for Error {
    fn from(e: LinAlgError) -> Self {
        Error::LinAlg(e)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Diagnostics {
    Interpolated { chart: &'static str, degree: usize, training: usize },
    Grassmann { order: usize, loss: f64 },
    Chart { chart: String },
}

#[derive(Clone, Debug)]
pub struct VectorState {
    pub axes: [Vec<usize>; 2],
    pub dimensions: [usize; 2],
    pub coordinates: [Vec<Expr>; 2],
    pub expression: Option<Expr>,
    pub diagnostics: Diagnostics,
    programs: OnceLock<Vec<Program>>,
}

impl VectorState {
    pub fn new(axes: [Vec<usize>; 2], dimensions: [usize; 2], coordinates: [Vec<Expr>; 2], expression: Option<Expr>, diagnostics: Diagnostics) -> Self {
        Self { axes, dimensions, coordinates, expression, diagnostics, programs: OnceLock::new() }
    }

    pub fn predict_latents(&self, x: &Mat) -> Result<(Mat, Mat), Error> {
        let d = self.axes[0].len() + self.axes[1].len();
        if x.cols() != d || !x.is_finite() {
            return Err(Error::Invalid("expected a finite matrix with one column per axis"));
        }
        let programs = self.programs.get_or_init(|| self.coordinates.iter().flatten().map(Program::new).collect());
        let columns = Columns::new(x);
        let values: Vec<Vec<f64>> = programs.iter().map(|p| columns.run(p, &[])).collect();
        let r = self.dimensions[0];
        Ok((Mat::from_cols(&values[..r]), Mat::from_cols(&values[r..])))
    }
}

fn units(g: &Mat) -> Mat {
    let mut out = Mat::zeros(g.rows(), g.cols());
    for i in 0..g.rows() {
        let row = g.row(i);
        let length = norm_last(row);
        if length > 0. {
            for (o, v) in out.row_mut(i).iter_mut().zip(row) {
                *o = v / length;
            }
        }
    }
    out
}

pub(crate) fn words(m: usize, degree: usize) -> Vec<Word> {
    (1..=degree).flat_map(|k| combinations_with_replacement(m, k)).collect()
}

pub fn jet(x: &Mat, words: &[Vec<usize>], n: usize) -> (Mat, Vec<Mat>) {
    let (rows, m) = x.shape();
    let width = words.len();
    let mut values = Mat::filled(rows, width, 1.);
    let mut grad: Vec<Mat> = (0..n).map(|_| Mat::zeros(m, width)).collect();
    for (j, word) in words.iter().enumerate() {
        for &i in word {
            for (row, g) in grad.iter_mut().enumerate() {
                let factor = x[(row, i)];
                for a in 0..m {
                    g[(a, j)] *= factor;
                }
                g[(i, j)] += values[(row, j)];
            }
            for row in 0..rows {
                values[(row, j)] *= x[(row, i)];
            }
        }
    }
    (values, grad)
}

pub(crate) fn polynomial(x: &[Expr], words: &[Word], coef: &[f64]) -> Expr {
    Expr::sum(words.iter().zip(coef).filter(|(_, c)| **c != 0.).map(|(word, c)| Expr::float(*c) * Expr::product(word.iter().map(|&i| x[i].clone()))))
}

fn kernel(matrix: &Mat) -> Result<Option<Mat>, LinAlgError> {
    let (rows, cols) = matrix.shape();
    if rows < cols || cols == 0 {
        return Ok(None);
    }
    let f = svd(matrix)?;
    let top = f.s[0];
    if top == 0. {
        return Ok(None);
    }
    let s: Vec<f64> = f.s.iter().map(|v| v / top).collect();
    if s.iter().any(|v| *v > 1e-7 && *v < 2e-5) {
        return Ok(None);
    }
    let null: Vec<usize> = (0..cols).filter(|&i| s[i] <= 1e-7).collect();
    Ok(Some(Mat::from_fn(cols, null.len(), |i, j| f.vt[(null[j], i)])))
}

struct Generators {
    coef: Mat,
    degrees: Vec<usize>,
}

fn pivot_gauge(frame: &Mat) -> Result<Mat, LinAlgError> {
    let width = frame.cols();
    if width == 0 {
        return Ok(frame.clone());
    }
    let transposed = frame.t();
    let (_, perm) = qr_pivot_r(&transposed);
    let pivots = frame.select_rows(&perm[..width]);
    Ok(solve_mat(&pivots.t(), &transposed)?.t())
}

fn indecomposables(matrix: &Mat, m: usize) -> Result<Option<Generators>, LinAlgError> {
    let Some(linear) = kernel(&Mat::from_fn(matrix.rows(), m, |i, j| matrix[(i, j)]))? else { return Ok(None) };
    let p = matrix.cols();
    let l = linear.cols();
    let pairs = combinations_with_replacement(m, 2);
    let mut low = Mat::zeros(p, l + l * (l + 1) / 2);
    for i in 0..m {
        for c in 0..l {
            low[(i, c)] = linear[(i, c)];
        }
    }
    for (col, ab) in combinations_with_replacement(l, 2).iter().enumerate() {
        let (a, b) = (ab[0], ab[1]);
        for (row, ij) in pairs.iter().enumerate() {
            let (i, j) = (ij[0], ij[1]);
            let cross = if i != j { linear[(j, a)] * linear[(i, b)] } else { 0. };
            low[(m + row, l + col)] = linear[(i, a)] * linear[(j, b)] + cross;
        }
    }
    let complement = tail_columns(&qr_complete(&low).0, low.cols());
    let Some(high) = kernel(&matrix.matmul(&complement))? else { return Ok(None) };
    let quadratic = complement.matmul(&high);
    let linear = pivot_gauge(&linear)?;
    let quadratic = pivot_gauge(&quadratic)?;
    let count = quadratic.cols();
    let mut coef = Mat::zeros(p, l + count);
    for i in 0..p {
        for c in 0..l {
            if i < m {
                coef[(i, c)] = linear[(i, c)];
            }
        }
        for c in 0..count {
            coef[(i, l + c)] = quadratic[(i, c)];
        }
    }
    for v in coef.as_mut_slice() {
        if v.abs() < 5e-13 {
            *v = 0.;
        }
    }
    let degrees = std::iter::repeat_n(1, l).chain(std::iter::repeat_n(2, count)).collect();
    Ok(Some(Generators { coef, degrees }))
}

#[derive(Clone, Debug)]
pub(crate) struct Integral {
    pub coordinates: Vec<Expr>,
    pub degrees: Vec<usize>,
}

pub(crate) fn integrate(x: &Mat, gradients: &[Mat], symbols: &[Expr]) -> Result<Option<Integral>, LinAlgError> {
    let n = gradients.len();
    let Some(first) = gradients.first() else { return Ok(None) };
    let (contexts, m) = first.shape();
    let g: Vec<Mat> = gradients.iter().map(units).collect();
    let scale = (contexts as f64).sqrt();
    let mut spectra: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut frames: Vec<Mat> = Vec::with_capacity(n);
    for panel in &g {
        let f = svd_full(panel)?;
        spectra.push(f.s.iter().map(|v| v / scale).collect());
        frames.push(f.vt);
    }
    let width = contexts.min(m);
    let peak: Vec<f64> = (0..width).map(|j| max_nan(spectra.iter().map(|s| s[j]))).collect();
    let r = peak.iter().filter(|v| **v > 2e-5).count();
    if !(0 < r && r < width) || peak[r] > 1e-7 {
        return Ok(None);
    }
    let weakest: Vec<f64> = spectra.iter().map(|s| s[r - 1]).collect();
    let visible = min_nan((0..m).map(|a| max_nan(g.iter().flat_map(|panel| panel.col_iter(a).map(f64::abs)))));
    if median(&weakest) < 2e-5 || visible < 2e-6 {
        return Ok(None);
    }
    let words = words(m, 2);
    let (_, dp) = jet(x, &words, n);
    let kept = n.saturating_sub(4);
    let mut system = Mat::zeros(kept * (m - r), words.len());
    for i in 0..kept {
        let annihilators = Mat::from_fn(m - r, m, |a, b| frames[i][(r + a, b)]);
        let block = annihilators.matmul(&dp[i]);
        for a in 0..m - r {
            for (o, v) in system.row_mut(i * (m - r) + a).iter_mut().zip(block.row(a)) {
                *o = v * weakest[i];
            }
        }
    }
    let Some(found) = indecomposables(&system, m)? else { return Ok(None) };
    if found.degrees.len() != r {
        return Ok(None);
    }
    let coef = found.coef;
    let jacobians: Vec<Mat> = dp.iter().map(|d| d.matmul(&coef)).collect();
    let mut defect = Mat::zeros(n, contexts);
    let mut singular = false;
    for (i, jac) in jacobians.iter().enumerate() {
        let f = svd(jac)?;
        singular |= f.s[f.s.len() - 1] <= 1e-7 * f.s[0];
        let along = g[i].matmul(&f.u);
        let back = along.matmul(&f.u.t());
        for c in 0..contexts {
            let rest: Vec<f64> = g[i].row(c).iter().zip(back.row(c)).map(|(a, b)| a - b).collect();
            defect[(i, c)] = norm_last(&rest);
        }
    }
    if singular || max_nan(defect.as_slice().iter().copied()) > 5e-7 {
        return Ok(None);
    }
    let coordinates = (0..r).map(|c| polynomial(symbols, &words, &coef.col(c))).collect();
    Ok(Some(Integral { coordinates, degrees: found.degrees }))
}
