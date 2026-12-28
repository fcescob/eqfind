use std::convert::Infallible;
use std::fmt;

use eqfind_linalg::Mat;

use crate::minpack::{self, Derivative, LmCallbacks, LmConfig};
use crate::util::EPS;

#[derive(Clone, Debug, PartialEq)]
pub struct LeastsqOptions {
    pub col_deriv: bool,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub maxfev: usize,
    pub epsfcn: Option<f64>,
    pub factor: f64,
    pub diag: Option<Vec<f64>>,
}

impl Default for LeastsqOptions {
    fn default() -> Self {
        Self { col_deriv: false, ftol: 1.49012e-8, xtol: 1.49012e-8, gtol: 0., maxfev: 0, epsfcn: None, factor: 100., diag: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LeastsqResult {
    pub x: Vec<f64>,
    pub cov_x: Option<Mat>,
    pub fvec: Vec<f64>,
    pub nfev: usize,
    pub njev: Option<usize>,
    pub fjac: Mat,
    pub ipvt: Vec<usize>,
    pub qtf: Vec<f64>,
    pub mesg: String,
    pub ier: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LeastsqError {
    Underdetermined { n: usize, m: usize },
    DfunShape { expected: (usize, usize), actual: (usize, usize) },
    SizeChanged,
    DiagShape,
}

impl fmt::Display for LeastsqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Underdetermined { n, m } => {
                write!(f, "Improper input: func input vector length N={n} must not exceed func output vector length M={m}")
            }
            Self::DfunShape { expected, actual } => {
                write!(
                    f,
                    "leastsq: there is a mismatch between the input and output shape of the 'Dfun' argument. Shape should be {expected:?} but it is {actual:?}."
                )
            }
            Self::SizeChanged => f.write_str("The array returned by a function changed size between calls"),
            Self::DiagShape => f.write_str("`diag` must have one entry per variable"),
        }
    }
}

impl std::error::Error for LeastsqError {}

#[derive(Clone, Debug, PartialEq)]
pub enum TryLeastsqError<E> {
    Leastsq(LeastsqError),
    Callback(E),
}

impl<E: fmt::Display> fmt::Display for TryLeastsqError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Leastsq(e) => e.fmt(f),
            Self::Callback(e) => e.fmt(f),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for TryLeastsqError<E> {}

impl<E> From<LeastsqError> for TryLeastsqError<E> {
    fn from(e: LeastsqError) -> Self {
        Self::Leastsq(e)
    }
}

struct Callbacks<F, D> {
    func: F,
    dfun: Option<D>,
    col_deriv: bool,
    m: usize,
    n: usize,
}

impl<F, D, E> Callbacks<F, D>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
    D: FnMut(&[f64]) -> Result<Mat, E>,
{
    fn residuals(&mut self, x: &[f64]) -> Result<Vec<f64>, TryLeastsqError<E>> {
        let f = (self.func)(x).map_err(TryLeastsqError::Callback)?;
        if f.len() != self.m {
            return Err(LeastsqError::SizeChanged.into());
        }
        Ok(f)
    }
}

impl<F, D, E> LmCallbacks<TryLeastsqError<E>> for Callbacks<F, D>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
    D: FnMut(&[f64]) -> Result<Mat, E>,
{
    fn fun(&mut self, x: &[f64], fvec: &mut [f64]) -> Result<(), TryLeastsqError<E>> {
        fvec.copy_from_slice(&self.residuals(x)?);
        Ok(())
    }

    fn jac(&mut self, x: &[f64], fjac: &mut [f64]) -> Result<(), TryLeastsqError<E>> {
        let (m, n) = (self.m, self.n);
        let dfun = self.dfun.as_mut().expect("lmder is only run with a Jacobian callback");
        let j = dfun(x).map_err(TryLeastsqError::Callback)?;
        if j.rows() * j.cols() != m * n {
            return Err(LeastsqError::SizeChanged.into());
        }
        let data = j.as_slice();
        if self.col_deriv {
            fjac.copy_from_slice(data);
        } else {
            for i in 0..m {
                for k in 0..n {
                    fjac[i + m * k] = data[i * n + k];
                }
            }
        }
        Ok(())
    }
}

fn check_dfun_shape(actual: (usize, usize), expected: (usize, usize)) -> Result<(), LeastsqError> {
    if actual == expected || expected.0 == 1 || expected.1 == 1 {
        return Ok(());
    }
    Err(LeastsqError::DfunShape { expected, actual })
}

fn upper_triangular_inverse(mut r: Mat) -> Option<Mat> {
    let n = r.rows();
    if (0..n).any(|j| r[(j, j)] == 0.) {
        return None;
    }
    for j in 0..n {
        r[(j, j)] = 1. / r[(j, j)];
        let ajj = -r[(j, j)];
        for k in 0..j {
            let temp = r[(k, j)];
            if temp != 0. {
                for i in 0..k {
                    r[(i, j)] += temp * r[(i, k)];
                }
                r[(k, j)] *= r[(k, k)];
            }
        }
        for i in 0..j {
            r[(i, j)] *= ajj;
        }
    }
    Some(r)
}

fn covariance(fjac: &Mat, ipvt: &[usize]) -> Option<Mat> {
    let n = ipvt.len();
    let r = Mat::from_fn(n, n, |i, j| if i <= j { fjac[(j, i)] } else { 0. });
    let inv_r = upper_triangular_inverse(r)?;
    let mut permuted = Mat::zeros(n, n);
    for (i, &p) in ipvt.iter().enumerate() {
        permuted.row_mut(p).copy_from_slice(inv_r.row(i));
    }
    Some(permuted.matmul(&permuted.t()))
}

fn message(ier: i32, ftol: f64, xtol: f64, gtol: f64, maxfev: usize) -> String {
    match ier {
        0 => "Improper input parameters.".to_owned(),
        1 => format!("Both actual and predicted relative reductions in the sum of squares\n  are at most {ftol:.6}"),
        2 => format!("The relative error between two consecutive iterates is at most {xtol:.6}"),
        3 => format!(
            "Both actual and predicted relative reductions in the sum of squares\n  are at most {ftol:.6} and the relative error between two consecutive iterates is at \n  most {xtol:.6}"
        ),
        4 => format!("The cosine of the angle between func(x) and any column of the\n  Jacobian is at most {gtol:.6} in absolute value"),
        5 => format!("Number of calls to function has reached maxfev = {maxfev}."),
        6 => format!("ftol={ftol:.6} is too small, no further reduction in the sum of squares\n  is possible."),
        7 => format!("xtol={xtol:.6} is too small, no further improvement in the approximate\n  solution is possible."),
        _ => format!("gtol={gtol:.6} is too small, func(x) is orthogonal to the columns of\n  the Jacobian to machine precision."),
    }
}

pub fn leastsq<F, D>(mut func: F, x0: &[f64], mut dfun: Option<D>, opts: &LeastsqOptions) -> Result<LeastsqResult, LeastsqError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
    D: FnMut(&[f64]) -> Mat,
{
    let dfun = dfun.as_mut().map(|d| move |x: &[f64]| Ok::<_, Infallible>(d(x)));
    match try_leastsq(|x| Ok::<_, Infallible>(func(x)), x0, dfun, opts) {
        Ok(result) => Ok(result),
        Err(TryLeastsqError::Leastsq(e)) => Err(e),
        Err(TryLeastsqError::Callback(never)) => match never {},
    }
}

pub fn try_leastsq<F, D, E>(mut func: F, x0: &[f64], mut dfun: Option<D>, opts: &LeastsqOptions) -> Result<LeastsqResult, TryLeastsqError<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
    D: FnMut(&[f64]) -> Result<Mat, E>,
{
    let n = x0.len();

    let m = func(x0).map_err(TryLeastsqError::Callback)?.len();
    if n > m {
        return Err(LeastsqError::Underdetermined { n, m }.into());
    }
    let (derivative, maxfev) = match dfun.as_mut() {
        Some(dfun) => {
            let shape = dfun(x0).map_err(TryLeastsqError::Callback)?.shape();
            check_dfun_shape(shape, if opts.col_deriv { (n, m) } else { (m, n) })?;
            (Derivative::Analytic, if opts.maxfev == 0 { 100 * (n + 1) } else { opts.maxfev })
        }
        None => (Derivative::Forward { epsfcn: opts.epsfcn.unwrap_or(EPS) }, if opts.maxfev == 0 { 200 * (n + 1) } else { opts.maxfev }),
    };

    let (mut diag, mode) = match &opts.diag {
        Some(diag) if diag.len() != n => return Err(LeastsqError::DiagShape.into()),
        Some(diag) => (diag.clone(), 2),
        None => (vec![0.; n], 1),
    };
    let cfg = LmConfig { ftol: opts.ftol, xtol: opts.xtol, gtol: opts.gtol, maxfev, mode, factor: opts.factor, derivative };

    let mut callbacks = Callbacks { func, dfun, col_deriv: opts.col_deriv, m, n };
    let fvec = callbacks.residuals(x0)?;
    let mut x = x0.to_vec();
    let out = minpack::lm(&mut callbacks, &mut x, fvec, &mut diag, &cfg)?;

    let fjac = Mat::from_vec(n, m, out.fjac);
    let cov_x = if (1..=4).contains(&out.info) { covariance(&fjac, &out.ipvt) } else { None };
    Ok(LeastsqResult {
        x,
        cov_x,
        fvec: out.fvec,
        nfev: out.nfev,
        njev: matches!(derivative, Derivative::Analytic).then_some(out.njev),
        fjac,
        ipvt: out.ipvt,
        qtf: out.qtf,
        mesg: message(out.info, opts.ftol, opts.xtol, opts.gtol, maxfev),
        ier: out.info,
    })
}
