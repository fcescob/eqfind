use eqfind_mpmath::elefun;
use eqfind_mpmath::mpf::{self, Fallible, Fault, Mpf, Round};
use num_bigint::BigInt;

use crate::expr::Fun;

const PREC: u64 = 53;
const WORKING: u64 = PREC + 4;

fn double(value: Fallible<Mpf>, beyond: impl FnOnce() -> f64) -> Option<f64> {
    match value {
        Ok(v) => Some(v.to_f64(Round::Nearest)),
        Err(Fault::Complex) => None,
        Err(Fault::ZeroDivision | Fault::Range) => Some(beyond()),
    }
}

pub(crate) fn apply(f: Fun, x: f64) -> Option<f64> {
    let arg = Mpf::from_f64(x);
    let nearest = Round::Nearest;
    let value = match f {
        Fun::Exp => elefun::exp(&arg, WORKING, Round::Down),
        Fun::Log if x < 0. => Err(Fault::Complex),
        Fun::Log => elefun::log(&arg, WORKING, nearest),
        Fun::Sin => elefun::sin(&arg, WORKING, nearest),
        Fun::Cos => elefun::cos(&arg, WORKING, nearest),
        Fun::Atan => elefun::atan(&arg, WORKING, nearest),
        Fun::Tan => elefun::tan(&arg, WORKING, nearest),
        Fun::Sinh => elefun::sinh(&arg, WORKING, nearest),
        Fun::Cosh => elefun::cosh(&arg, WORKING, nearest),
        Fun::Tanh => elefun::tanh(&arg, WORKING, nearest),
        Fun::Asin => elefun::asin(&arg, WORKING, nearest),
        Fun::Acos => elefun::acos(&arg, WORKING, nearest),
        Fun::Asinh => elefun::asinh(&arg, WORKING, nearest),
        Fun::Acosh => elefun::acosh(&arg, WORKING, nearest),
        Fun::Atanh => elefun::atanh(&arg, WORKING, nearest),
        Fun::Abs | Fun::Sign | Fun::Floor | Fun::Ceiling => return Some(f.apply(x)),
    };
    double(value, || f.apply(x))
}

pub(crate) fn powi(x: f64, n: i128) -> f64 {
    match n {
        0 => 1.,
        1 => x,
        2 => x * x,
        -1 => 1. / x,
        _ => match mpf::pow_int(&Mpf::from_f64(x), &BigInt::from(n), PREC, Round::Nearest) {
            Ok(v) => v.to_f64(Round::Nearest),
            Err(_) => x.powf(n as f64),
        },
    }
}

pub(crate) fn powf(x: f64, t: f64) -> Option<f64> {
    if t == 0.5 {
        return (x > 0.).then(|| x.sqrt());
    }
    double(elefun::pow(&Mpf::from_f64(x), &Mpf::from_f64(t), PREC, Round::Nearest), || x.powf(t))
}
