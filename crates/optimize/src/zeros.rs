use std::fmt;

use crate::util::{EPS, fmadd};

pub const BRENTQ_XTOL: f64 = 2e-12;
pub const BRENTQ_RTOL: f64 = 4. * EPS;
pub const BRENTQ_MAXITER: usize = 100;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootResults {
    pub root: f64,
    pub iterations: usize,
    pub function_calls: usize,
    pub converged: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BrentqError {
    XtolNotPositive,
    RtolTooSmall,
    SameSign,
    Nan { x: f64, function_calls: usize },
    NotConverged { iterations: usize, root: f64 },
}

impl fmt::Display for BrentqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::XtolNotPositive => f.write_str("xtol too small (<= 0)"),
            Self::RtolTooSmall => write!(f, "rtol too small (< {BRENTQ_RTOL:e})"),
            Self::SameSign => f.write_str("f(a) and f(b) must have different signs"),
            Self::Nan { x, .. } => write!(f, "The function value at x={x} is NaN; solver cannot continue."),
            Self::NotConverged { iterations, .. } => write!(f, "Failed to converge after {iterations} iterations."),
        }
    }
}

impl std::error::Error for BrentqError {}

pub fn brentq(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, xtol: f64, rtol: f64, maxiter: usize) -> Result<RootResults, BrentqError> {
    if xtol <= 0. {
        return Err(BrentqError::XtolNotPositive);
    }
    if rtol < BRENTQ_RTOL {
        return Err(BrentqError::RtolTooSmall);
    }

    let mut function_calls = 0;
    let mut eval = |x: f64, function_calls: &mut usize| {
        let fx = f(x);
        *function_calls += 1;
        if fx.is_nan() { Err(BrentqError::Nan { x, function_calls: *function_calls }) } else { Ok(fx) }
    };

    let (mut xpre, mut xcur) = (a, b);
    let (mut xblk, mut fblk) = (0f64, 0f64);
    let (mut spre, mut scur) = (0f64, 0f64);

    let mut fpre = eval(xpre, &mut function_calls)?;
    let mut fcur = eval(xcur, &mut function_calls)?;
    if fpre == 0. {
        return Ok(RootResults { root: xpre, iterations: 0, function_calls: 2, converged: true });
    }
    if fcur == 0. {
        return Ok(RootResults { root: xcur, iterations: 0, function_calls: 2, converged: true });
    }
    if fpre.is_sign_negative() == fcur.is_sign_negative() {
        return Err(BrentqError::SameSign);
    }

    for iteration in 1..=maxiter {
        if fpre != 0. && fcur != 0. && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;

            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }

        let delta = fmadd(rtol, xcur.abs(), xtol) / 2.;
        let sbis = (xblk - xcur) / 2.;
        if fcur == 0. || sbis.abs() < delta {
            return Ok(RootResults { root: xcur, iterations: iteration, function_calls, converged: true });
        }

        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * fmadd(fblk, dblk, -(fpre * dpre)) / (dblk * dpre * (fblk - fpre))
            };
            let (a, b) = (spre.abs(), fmadd(3., sbis.abs(), -delta));
            if 2. * stry.abs() < if a < b { a } else { b } {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }

        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0. { delta } else { -delta };
        }

        fcur = eval(xcur, &mut function_calls)?;
    }
    Err(BrentqError::NotConverged { iterations: maxiter, root: xcur })
}
