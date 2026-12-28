use std::convert::Infallible;
use std::fmt;

use eqfind_linalg::Mat;

use crate::minpack::{self, Derivative, LmCallbacks, LmConfig};
use crate::trf;
use crate::util::{EPS, dot, fmadd, norm_inf};
use crate::vector_function::{Failure, VectorFunction};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LsqMethod {
    #[default]
    Trf,
    Lm,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum XScale {
    #[default]
    Auto,
    Jac,
    Scalar(f64),
    Vector(Vec<f64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    pub lb: Vec<f64>,
    pub ub: Vec<f64>,
}

impl Bounds {
    pub fn new(lb: Vec<f64>, ub: Vec<f64>) -> Self {
        Self { lb, ub }
    }

    pub fn uniform(n: usize, lb: f64, ub: f64) -> Self {
        Self { lb: vec![lb; n], ub: vec![ub; n] }
    }
}

pub type JacobianFn<'a> = dyn Fn(&[f64]) -> Mat + 'a;

pub struct LsqOptions<'a> {
    pub jac: Option<Box<JacobianFn<'a>>>,
    pub bounds: Option<Bounds>,
    pub method: LsqMethod,
    pub ftol: Option<f64>,
    pub xtol: Option<f64>,
    pub gtol: Option<f64>,
    pub x_scale: XScale,
    pub max_nfev: Option<usize>,
}

impl Default for LsqOptions<'_> {
    fn default() -> Self {
        Self { jac: None, bounds: None, method: LsqMethod::Trf, ftol: Some(1e-8), xtol: Some(1e-8), gtol: Some(1e-8), x_scale: XScale::Auto, max_nfev: None }
    }
}

impl fmt::Debug for LsqOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LsqOptions")
            .field("jac", &if self.jac.is_some() { "callable" } else { "2-point" })
            .field("bounds", &self.bounds)
            .field("method", &self.method)
            .field("ftol", &self.ftol)
            .field("xtol", &self.xtol)
            .field("gtol", &self.gtol)
            .field("x_scale", &self.x_scale)
            .field("max_nfev", &self.max_nfev)
            .finish()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LsqResult {
    pub x: Vec<f64>,
    pub cost: f64,
    pub fun: Vec<f64>,
    pub jac: Mat,
    pub grad: Vec<f64>,
    pub optimality: f64,
    pub active_mask: Vec<i8>,
    pub nfev: usize,
    pub njev: Option<usize>,
    pub status: i32,
    pub success: bool,
    pub message: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LsqError {
    EmptyX0,
    MaxNfevNotPositive,
    BoundsShape,
    LmWithBounds,
    BoundsOrder,
    InfeasibleX0,
    InvalidXScale,
    LmToleranceBelowEps,
    AllTolerancesBelowEps,
    NonFiniteInitialResiduals,
    LmUnderdetermined,
    JacobianShape { expected: (usize, usize), actual: (usize, usize) },
    ResidualSizeChanged,
    NonFiniteJacobian,
    SvdNotConverged,
    TrustRegion(&'static str),
}

impl fmt::Display for LsqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyX0 => f.write_str("`x0` must have at least one element."),
            Self::MaxNfevNotPositive => f.write_str("`max_nfev` must be None or positive integer."),
            Self::BoundsShape => f.write_str("Inconsistent shapes between bounds and `x0`."),
            Self::LmWithBounds => f.write_str("Method 'lm' doesn't support bounds."),
            Self::BoundsOrder => f.write_str("Each lower bound must be strictly less than each upper bound."),
            Self::InfeasibleX0 => f.write_str("Initial guess is outside of provided bounds"),
            Self::InvalidXScale => f.write_str("`x_scale` must be 'jac' or array_like with positive numbers."),
            Self::LmToleranceBelowEps => f.write_str("All tolerances must be higher than machine epsilon (2.22e-16) for method 'lm'."),
            Self::AllTolerancesBelowEps => f.write_str("At least one of the tolerances must be higher than machine epsilon (2.22e-16)."),
            Self::NonFiniteInitialResiduals => f.write_str("Residuals are not finite in the initial point."),
            Self::LmUnderdetermined => f.write_str("Method 'lm' doesn't work when the number of residuals is less than the number of variables."),
            Self::JacobianShape { expected, actual } => {
                write!(f, "The return value of `jac` has wrong shape: expected {expected:?}, actual {actual:?}.")
            }
            Self::ResidualSizeChanged => f.write_str("The array returned by a function changed size between calls"),
            Self::NonFiniteJacobian => f.write_str("array must not contain infs or NaNs"),
            Self::SvdNotConverged => f.write_str("SVD did not converge"),
            Self::TrustRegion(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for LsqError {}

#[derive(Clone, Debug, PartialEq)]
pub enum TryLsqError<E> {
    Lsq(LsqError),
    Fun(E),
}

impl<E: fmt::Display> fmt::Display for TryLsqError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lsq(e) => e.fmt(f),
            Self::Fun(e) => e.fmt(f),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for TryLsqError<E> {}

pub(crate) enum Scale {
    Jac,
    Values(Vec<f64>),
}

const MSG_IMPROPER: &str = "Improper input parameters status returned from `leastsq`";
const MSG_MAX_NFEV: &str = "The maximum number of function evaluations is exceeded.";
const MSG_GTOL: &str = "`gtol` termination condition is satisfied.";
const MSG_FTOL: &str = "`ftol` termination condition is satisfied.";
const MSG_XTOL: &str = "`xtol` termination condition is satisfied.";
const MSG_BOTH: &str = "Both `ftol` and `xtol` termination conditions are satisfied.";

pub(crate) struct RawResult {
    pub x: Vec<f64>,
    pub cost: f64,
    pub fun: Vec<f64>,
    pub jac: Mat,
    pub grad: Vec<f64>,
    pub optimality: f64,
    pub active_mask: Vec<i8>,
    pub nfev: usize,
    pub njev: Option<usize>,
    pub status: i32,
}

pub(crate) fn compute_grad(j: &Mat, f: &[f64]) -> Vec<f64> {
    let mut g = vec![0.; j.cols()];
    for (row, &fi) in j.row_iter().zip(f) {
        for (gk, &jk) in g.iter_mut().zip(row) {
            *gk = fmadd(jk, fi, *gk);
        }
    }
    g
}

struct Minpack<'v, 'a, F>(&'v mut VectorFunction<'a, F>);

impl<F, E> LmCallbacks<Failure<E>> for Minpack<'_, '_, F>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    fn fun(&mut self, x: &[f64], fvec: &mut [f64]) -> Result<(), Failure<E>> {
        fvec.copy_from_slice(self.0.fun(x)?);
        Ok(())
    }

    fn jac(&mut self, x: &[f64], fjac: &mut [f64]) -> Result<(), Failure<E>> {
        let j = self.0.jac(x)?;
        let m = j.rows();
        for (i, row) in j.row_iter().enumerate() {
            for (k, &v) in row.iter().enumerate() {
                fjac[i + m * k] = v;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn call_minpack<F, E>(
    vf: &mut VectorFunction<'_, F>,
    x0: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    x_scale: &Scale,
    user_jac: bool,
) -> Result<RawResult, Failure<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    let n = x0.len();
    let (mut diag, mode) = match x_scale {
        Scale::Jac => (vec![0.; n], 1),
        Scale::Values(s) => (s.iter().map(|v| 1. / v).collect(), 2),
    };
    let cfg = LmConfig { ftol, xtol, gtol, maxfev: max_nfev.unwrap_or(100 * n), mode, factor: 100., derivative: Derivative::Analytic };

    let mut x = x0.to_vec();
    let fvec = vf.fun(&x)?.to_vec();
    let out = minpack::lm(&mut Minpack(vf), &mut x, fvec, &mut diag, &cfg)?;

    let f = out.fvec;
    let jac = vf.jac(&x)?.clone();
    let cost = 0.5 * dot(&f, &f);
    let grad = compute_grad(&jac, &f);
    let optimality = norm_inf(&grad);
    let status = match out.info {
        0 => -1,
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 1,
        5 => 0,
        info => unreachable!("tolerances of at least machine epsilon exclude MINPACK info {info}"),
    };
    Ok(RawResult { x, cost, fun: f, jac, grad, optimality, active_mask: vec![0; n], nfev: out.nfev, njev: user_jac.then_some(out.njev), status })
}

fn tolerance(tol: Option<f64>) -> f64 {
    tol.unwrap_or(0.)
}

pub fn least_squares<F>(mut fun: F, x0: &[f64], opts: &LsqOptions<'_>) -> Result<LsqResult, LsqError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    match try_least_squares(|x| Ok::<_, Infallible>(fun(x)), x0, opts) {
        Ok(result) => Ok(result),
        Err(TryLsqError::Lsq(e)) => Err(e),
        Err(TryLsqError::Fun(never)) => match never {},
    }
}

pub fn try_least_squares<F, E>(fun: F, x0: &[f64], opts: &LsqOptions<'_>) -> Result<LsqResult, TryLsqError<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    solve(fun, x0, opts).map_err(|failure| match failure {
        Failure::User(e) => TryLsqError::Fun(e),
        Failure::Invalid(e) => TryLsqError::Lsq(e),
    })
}

fn solve<F, E>(fun: F, x0: &[f64], opts: &LsqOptions<'_>) -> Result<LsqResult, Failure<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    let n = x0.len();
    let method = opts.method;
    if n == 0 {
        return Err(LsqError::EmptyX0.into());
    }
    if opts.max_nfev == Some(0) {
        return Err(LsqError::MaxNfevNotPositive.into());
    }

    let (lb, ub) = match &opts.bounds {
        Some(b) => (b.lb.clone(), b.ub.clone()),
        None => (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]),
    };
    let unbounded = lb.iter().zip(&ub).all(|(&l, &u)| l == f64::NEG_INFINITY && u == f64::INFINITY);
    if method == LsqMethod::Lm && !unbounded {
        return Err(LsqError::LmWithBounds.into());
    }
    if lb.len() != n || ub.len() != n {
        return Err(LsqError::BoundsShape.into());
    }
    if lb.iter().zip(&ub).any(|(l, u)| l >= u) {
        return Err(LsqError::BoundsOrder.into());
    }
    if !trf::in_bounds(x0, &lb, &ub) {
        return Err(LsqError::InfeasibleX0.into());
    }

    let x_scale = match &opts.x_scale {
        XScale::Auto if method == LsqMethod::Lm => Scale::Jac,
        XScale::Auto => Scale::Values(vec![1.; n]),
        XScale::Jac => Scale::Jac,
        XScale::Scalar(s) => Scale::Values(vec![*s; n]),
        XScale::Vector(v) => Scale::Values(v.clone()),
    };
    if let Scale::Values(v) = &x_scale
        && (!v.iter().all(|s| s.is_finite() && *s > 0.) || v.len() != n)
    {
        return Err(LsqError::InvalidXScale.into());
    }

    let (ftol, xtol, gtol) = (tolerance(opts.ftol), tolerance(opts.xtol), tolerance(opts.gtol));
    if method == LsqMethod::Lm && (ftol < EPS || xtol < EPS || gtol < EPS) {
        return Err(LsqError::LmToleranceBelowEps.into());
    }
    if ftol < EPS && xtol < EPS && gtol < EPS {
        return Err(LsqError::AllTolerancesBelowEps.into());
    }

    let x0 = match method {
        LsqMethod::Trf => trf::make_strictly_feasible(x0, &lb, &ub, 1e-10),
        LsqMethod::Lm => x0.to_vec(),
    };

    let mut vf = VectorFunction::new(fun, &x0, opts.jac.as_deref(), &lb, &ub)?;
    let f0 = vf.fun(&x0)?.to_vec();
    let j0 = vf.jac(&x0)?.clone();
    let m = vf.m();

    if !f0.iter().all(|v| v.is_finite()) {
        return Err(LsqError::NonFiniteInitialResiduals.into());
    }
    if method == LsqMethod::Lm && m < n {
        return Err(LsqError::LmUnderdetermined.into());
    }
    if j0.shape() != (m, n) {
        return Err(LsqError::JacobianShape { expected: (m, n), actual: j0.shape() }.into());
    }

    let raw = match method {
        LsqMethod::Lm => call_minpack(&mut vf, &x0, ftol, xtol, gtol, opts.max_nfev, &x_scale, opts.jac.is_some())?,
        LsqMethod::Trf => trf::trf(&mut vf, &x0, f0, j0, &lb, &ub, ftol, xtol, gtol, opts.max_nfev, &x_scale)?,
    };

    let message = match raw.status {
        -1 => MSG_IMPROPER,
        0 => MSG_MAX_NFEV,
        1 => MSG_GTOL,
        2 => MSG_FTOL,
        3 => MSG_XTOL,
        _ => MSG_BOTH,
    };
    Ok(LsqResult {
        x: raw.x,
        cost: raw.cost,
        fun: raw.fun,
        jac: raw.jac,
        grad: raw.grad,
        optimality: raw.optimality,
        active_mask: raw.active_mask,
        nfev: raw.nfev,
        njev: raw.njev,
        status: raw.status,
        success: raw.status > 0,
        message,
    })
}
