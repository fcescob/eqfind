use std::fmt;

use crate::util::{np_maximum, np_sign};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarMethod {
    Brent,
    Bounded,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bracket {
    Two(f64, f64),
    Three(f64, f64, f64),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MinimizeScalarOptions {
    pub bracket: Option<Bracket>,
    pub bounds: Option<(f64, f64)>,
    pub method: Option<ScalarMethod>,
    pub tol: Option<f64>,
    pub xtol: Option<f64>,
    pub xatol: Option<f64>,
    pub maxiter: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScalarResult {
    pub x: f64,
    pub fun: f64,
    pub nit: usize,
    pub nfev: usize,
    pub success: bool,
    pub status: Option<i32>,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MinimizeScalarError {
    BoundsWithBrent,
    BoundsRequired,
    BoundsNotFinite,
    BoundsOrder,
    NegativeTolerance,
    BracketOrder,
    BracketValues,
    BracketNotFound,
}

impl fmt::Display for MinimizeScalarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BoundsWithBrent => "Use of `bounds` is incompatible with 'method=brent'.",
            Self::BoundsRequired => "The `bounds` parameter is mandatory for method `bounded`.",
            Self::BoundsNotFinite => "Optimization bounds must be finite scalars.",
            Self::BoundsOrder => "The lower bound exceeds the upper bound.",
            Self::NegativeTolerance => "tolerance should be >= 0",
            Self::BracketOrder => "Bracketing values (xa, xb, xc) do not fulfill this requirement: (xa < xb) and (xb < xc)",
            Self::BracketValues => "Bracketing values (xa, xb, xc) do not fulfill this requirement: (f(xb) < f(xa)) and (f(xb) < f(xc))",
            Self::BracketNotFound => {
                "No valid bracket was found before the iteration limit was reached. Consider trying different initial points or increasing `maxiter`."
            }
        })
    }
}

impl std::error::Error for MinimizeScalarError {}

const NAN_MESSAGE: &str = "NaN result encountered.";
const INVALID_BRACKET: &str = "The algorithm terminated without finding a valid bracket. Consider trying different initial points.";

struct Bracketed {
    x: [f64; 3],
    f: [f64; 3],
    funcalls: usize,
}

enum Search {
    Valid(Bracketed),
    Invalid(Bracketed),
}

fn bracket(func: &mut impl FnMut(f64) -> f64, mut xa: f64, mut xb: f64) -> Result<Search, MinimizeScalarError> {
    #[allow(clippy::approx_constant)]
    const GOLD: f64 = 1.618034;
    const VERY_SMALL: f64 = 1e-21;
    const GROW_LIMIT: f64 = 110.;
    const MAXITER: usize = 1000;

    let mut fa = func(xa);
    let mut fb = func(xb);
    if fa < fb {
        std::mem::swap(&mut xa, &mut xb);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut xc = xb + GOLD * (xb - xa);
    let mut fc = func(xc);
    let mut funcalls = 3;
    let mut iter = 0;
    while fc < fb {
        let tmp1 = (xb - xa) * (fb - fc);
        let tmp2 = (xb - xc) * (fb - fa);
        let val = tmp2 - tmp1;
        let denom = if val.abs() < VERY_SMALL { 2. * VERY_SMALL } else { 2. * val };
        let mut w = xb - ((xb - xc) * tmp2 - (xb - xa) * tmp1) / denom;
        let wlim = xb + GROW_LIMIT * (xc - xb);
        if iter > MAXITER {
            return Err(MinimizeScalarError::BracketNotFound);
        }
        iter += 1;
        let fw;
        if (w - xc) * (xb - w) > 0. {
            let trial = func(w);
            funcalls += 1;
            if trial < fc {
                xa = xb;
                xb = w;
                fa = fb;
                fb = trial;
                break;
            } else if trial > fb {
                xc = w;
                fc = trial;
                break;
            }
            w = xc + GOLD * (xc - xb);
            fw = func(w);
            funcalls += 1;
        } else if (w - wlim) * (wlim - xc) >= 0. {
            w = wlim;
            fw = func(w);
            funcalls += 1;
        } else if (w - wlim) * (xc - w) > 0. {
            let trial = func(w);
            funcalls += 1;
            if trial < fc {
                xb = xc;
                xc = w;
                w = xc + GOLD * (xc - xb);
                fb = fc;
                fc = trial;
                fw = func(w);
                funcalls += 1;
            } else {
                fw = trial;
            }
        } else {
            w = xc + GOLD * (xc - xb);
            fw = func(w);
            funcalls += 1;
        }
        xa = xb;
        xb = xc;
        xc = w;
        fa = fb;
        fb = fc;
        fc = fw;
    }

    let cond1 = (fb < fc && fb <= fa) || (fb < fa && fb <= fc);
    let cond2 = (xa < xb && xb < xc) || (xc < xb && xb < xa);
    let cond3 = xa.is_finite() && xb.is_finite() && xc.is_finite();
    let found = Bracketed { x: [xa, xb, xc], f: [fa, fb, fc], funcalls };
    Ok(if cond1 && cond2 && cond3 { Search::Valid(found) } else { Search::Invalid(found) })
}

fn brent(func: &mut impl FnMut(f64) -> f64, brack: Option<Bracket>, tol: f64, maxiter: usize) -> Result<ScalarResult, MinimizeScalarError> {
    const MINTOL: f64 = 1.0e-11;
    const CG: f64 = 0.3819660;

    if tol < 0. {
        return Err(MinimizeScalarError::NegativeTolerance);
    }

    let search = match brack {
        None => bracket(func, 0., 1.)?,
        Some(Bracket::Two(xa, xb)) => bracket(func, xa, xb)?,
        Some(Bracket::Three(mut xa, xb, mut xc)) => {
            if xa > xc {
                std::mem::swap(&mut xa, &mut xc);
            }
            if !(xa < xb && xb < xc) {
                return Err(MinimizeScalarError::BracketOrder);
            }
            let fa = func(xa);
            let fb = func(xb);
            let fc = func(xc);
            if !(fb < fa && fb < fc) {
                return Err(MinimizeScalarError::BracketValues);
            }
            Search::Valid(Bracketed { x: [xa, xb, xc], f: [fa, fb, fc], funcalls: 3 })
        }
    };
    let Bracketed { x: [xa, xb, xc], f: [_, fb, _], mut funcalls } = match search {
        Search::Valid(found) => found,
        Search::Invalid(Bracketed { x: xs, f: fs, funcalls }) => {
            let (x, fun) = if xs.iter().chain(&fs).any(|v| v.is_nan()) {
                (f64::NAN, f64::NAN)
            } else {
                let imin = (0..3).fold(0, |best, i| if fs[i] < fs[best] { i } else { best });
                (xs[imin], fs[imin])
            };
            return Ok(ScalarResult { x, fun, nit: 0, nfev: funcalls, success: false, status: None, message: INVALID_BRACKET.to_owned() });
        }
    };

    let (mut x, mut w, mut v) = (xb, xb, xb);
    let (mut fx, mut fw, mut fv) = (fb, fb, fb);
    let (mut a, mut b) = if xa < xc { (xa, xc) } else { (xc, xa) };
    let mut deltax = 0f64;
    let mut rat = 0f64;
    let mut iter = 0;
    while iter < maxiter {
        let tol1 = tol * x.abs() + MINTOL;
        let tol2 = 2. * tol1;
        let xmid = 0.5 * (a + b);
        if (x - xmid).abs() < (tol2 - 0.5 * (b - a)) {
            break;
        }
        if deltax.abs() <= tol1 {
            deltax = if x >= xmid { a - x } else { b - x };
            rat = CG * deltax;
        } else {
            let tmp1 = (x - w) * (fx - fv);
            let mut tmp2 = (x - v) * (fx - fw);
            let mut p = (x - v) * tmp2 - (x - w) * tmp1;
            tmp2 = 2. * (tmp2 - tmp1);
            if tmp2 > 0. {
                p = -p;
            }
            tmp2 = tmp2.abs();
            let dx_temp = deltax;
            deltax = rat;
            if p > tmp2 * (a - x) && p < tmp2 * (b - x) && p.abs() < (0.5 * tmp2 * dx_temp).abs() {
                rat = p * 1. / tmp2;
                let u = x + rat;
                if (u - a) < tol2 || (b - u) < tol2 {
                    rat = if xmid - x >= 0. { tol1 } else { -tol1 };
                }
            } else {
                deltax = if x >= xmid { a - x } else { b - x };
                rat = CG * deltax;
            }
        }

        let u = if rat.abs() < tol1 { if rat >= 0. { x + tol1 } else { x - tol1 } } else { x + rat };
        let fu = func(u);
        funcalls += 1;

        if fu > fx {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                w = u;
                fv = fw;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        } else {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            w = x;
            x = u;
            fv = fw;
            fw = fx;
            fx = fu;
        }
        iter += 1;
    }

    let nan = x.is_nan() || fx.is_nan();
    let success = iter < maxiter && !nan;
    let message = if success {
        format!("\nOptimization terminated successfully;\nThe returned value satisfies the termination criteria\n(using xtol = {tol:e} )")
    } else if nan {
        NAN_MESSAGE.to_owned()
    } else {
        "\nMaximum number of iterations exceeded".to_owned()
    };
    Ok(ScalarResult { x, fun: fx, nit: iter, nfev: funcalls, success, status: None, message })
}

fn bounded(func: &mut impl FnMut(f64) -> f64, bounds: (f64, f64), xatol: f64, maxfun: usize) -> Result<ScalarResult, MinimizeScalarError> {
    let (x1, x2) = bounds;
    if !(x1.is_finite() && x2.is_finite()) {
        return Err(MinimizeScalarError::BoundsNotFinite);
    }
    if x1 > x2 {
        return Err(MinimizeScalarError::BoundsOrder);
    }

    let mut flag = 0;
    let sqrt_eps = 2.2e-16f64.sqrt();
    let golden_mean = 0.5 * (3. - 5f64.sqrt());
    let (mut a, mut b) = (x1, x2);
    let mut fulc = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0f64, 0f64);
    let mut x = xf;
    let mut fx = func(x);
    let mut num = 1;
    let mut fu = f64::INFINITY;

    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / 3.;
    let mut tol2 = 2. * tol1;

    while (xf - xm).abs() > (tol2 - 0.5 * (b - a)) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let mut r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2. * (q - r);
            if q > 0. {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = rat;

            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = (p + 0.) / q;
                x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2 {
                    let si = np_sign(xm - xf) + if xm - xf == 0. { 1. } else { 0. };
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }

        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }

        let si = np_sign(rat) + if rat == 0. { 1. } else { 0. };
        x = xf + si * np_maximum(rat.abs(), tol1);
        fu = func(x);
        num += 1;

        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            (fulc, ffulc) = (nfc, fnfc);
            (nfc, fnfc) = (xf, fx);
            (xf, fx) = (x, fu);
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                (fulc, ffulc) = (nfc, fnfc);
                (nfc, fnfc) = (x, fu);
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                (fulc, ffulc) = (x, fu);
            }
        }

        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.;
        tol2 = 2. * tol1;

        if num >= maxfun {
            flag = 1;
            break;
        }
    }

    if xf.is_nan() || fx.is_nan() || fu.is_nan() {
        flag = 2;
    }
    let message = match flag {
        0 => "Solution found.",
        1 => "Maximum number of function calls reached.",
        _ => NAN_MESSAGE,
    };
    Ok(ScalarResult { x: xf, fun: fx, nit: num, nfev: num, success: flag == 0, status: Some(flag), message: message.to_owned() })
}

pub fn minimize_scalar(mut fun: impl FnMut(f64) -> f64, opts: &MinimizeScalarOptions) -> Result<ScalarResult, MinimizeScalarError> {
    let method = opts.method.unwrap_or(if opts.bounds.is_some() { ScalarMethod::Bounded } else { ScalarMethod::Brent });
    let maxiter = opts.maxiter.unwrap_or(500);
    match method {
        ScalarMethod::Brent => {
            if opts.bounds.is_some() {
                return Err(MinimizeScalarError::BoundsWithBrent);
            }
            brent(&mut fun, opts.bracket, opts.xtol.or(opts.tol).unwrap_or(1.48e-8), maxiter)
        }
        ScalarMethod::Bounded => {
            let bounds = opts.bounds.ok_or(MinimizeScalarError::BoundsRequired)?;
            bounded(&mut fun, bounds, opts.xatol.or(opts.tol).unwrap_or(1e-5), maxiter)
        }
    }
}
