use num_bigint::BigInt;
use rustc_hash::FxHashMap;

use eqfind_core::expr::exact_fraction;
use eqfind_core::{Expr, Fun, Node, Num, Rat, Sym};

use crate::interval::{self, Interval};
use crate::replay::digits_to_bits;
use eqfind_mpmath::mpf::{self, Mpf};

#[derive(Clone, PartialEq, Debug)]
pub enum Endpoint {
    Float(f64),
    Ratio(BigInt, BigInt),
}

impl From<f64> for Endpoint {
    fn from(x: f64) -> Endpoint {
        Endpoint::Float(x)
    }
}

impl From<i64> for Endpoint {
    fn from(n: i64) -> Endpoint {
        Endpoint::Ratio(BigInt::from(n), BigInt::from(1))
    }
}

impl From<Rat> for Endpoint {
    fn from(r: Rat) -> Endpoint {
        Endpoint::Ratio(BigInt::from(r.numer()), BigInt::from(r.denom()))
    }
}

pub fn input_box(ranges: &[(f64, f64)]) -> Vec<(Sym, Endpoint, Endpoint)> {
    ranges.iter().enumerate().map(|(i, (lo, hi))| (Sym(i as u32), Endpoint::Float(*lo), Endpoint::Float(*hi))).collect()
}

struct Walk<'a> {
    prec: u64,
    bounds: &'a [(Sym, Endpoint, Endpoint)],
    values: FxHashMap<Expr, Interval>,
}

fn ratio(p: &BigInt, q: &BigInt, prec: u64) -> Option<Interval> {
    interval::div(&interval::from_int(p, prec), &interval::from_int(q, prec), prec).ok()
}

fn endpoint(x: &Endpoint, prec: u64) -> Option<Interval> {
    match x {
        Endpoint::Float(v) => Some(interval::from_f64(*v, prec)),
        Endpoint::Ratio(p, q) => ratio(p, q, prec),
    }
}

impl Walk<'_> {
    fn number(&self, n: Num) -> Option<Interval> {
        match n {
            Num::Rat(r) => ratio(&BigInt::from(r.numer()), &BigInt::from(r.denom()), self.prec),
            Num::Float(x) => {
                let (p, q) = exact_fraction(x)?;
                ratio(&p, &q, self.prec)
            }
        }
    }

    fn power(&mut self, b: &Expr, x: &Expr) -> Option<Interval> {
        let prec = self.prec;
        let exponent = self.visit(x)?;
        let t = self.visit(b)?;
        let zero = Mpf::zero();
        let integer = x.as_rat().filter(|r| r.is_integer());
        if integer.is_none() && mpf::lt(&t.lo, &zero) {
            return None;
        }
        if mpf::le(&t.lo, &zero) && mpf::le(&zero, &t.hi) && mpf::le(&exponent.lo, &zero) {
            return None;
        }
        if x.as_rat() == Some(Rat::HALF) {
            return interval::sqrt(&t, prec).ok();
        }
        if let Some(k) = integer {
            if exponent.lo == exponent.hi {
                return interval::pow_int(&t, &BigInt::from(k.numer()), prec).ok();
            }
            if !mpf::gt(&t.lo, &zero) {
                return None;
            }
            let log = interval::log(&t, prec + 20).ok()?;
            return interval::exp(&interval::mul(&log, &exponent, prec + 20), prec).ok();
        }
        if mpf::gt(&t.lo, &zero) {
            let log = interval::log(&t, prec).ok()?;
            return interval::exp(&interval::mul(&log, &exponent, prec), prec).ok();
        }
        None
    }

    fn visit(&mut self, e: &Expr) -> Option<Interval> {
        if let Some(v) = self.values.get(e) {
            return Some(v.clone());
        }
        let prec = self.prec;
        let v = match e.node() {
            Node::Sym(s) => {
                let (_, lo, hi) = self.bounds.iter().find(|(g, ..)| g == s)?;
                let range = Interval { lo: endpoint(lo, prec)?.lo, hi: endpoint(hi, prec)?.hi };
                if !mpf::le(&range.lo, &range.hi) {
                    return None;
                }
                range
            }
            Node::Num(n) => self.number(*n)?,
            Node::Pi => interval::pi(prec).ok()?,
            Node::E => interval::e(prec).ok()?,
            Node::Special(_) => return None,
            Node::Add(args) => {
                let mut acc = Interval::point(Mpf::zero());
                for a in args.iter() {
                    acc = interval::add(&acc, &self.visit(a)?, prec).ok()?;
                }
                acc
            }
            Node::Mul(args) => {
                let mut acc = Interval::point(Mpf::one());
                for a in args.iter() {
                    acc = interval::mul(&acc, &self.visit(a)?, prec);
                }
                acc
            }
            Node::Pow(b, x) => self.power(b, x)?,
            Node::Fun(f, a) => {
                let t = self.visit(a)?;
                match f {
                    Fun::Cos => interval::cos_sin(&t, prec).ok()?.0,
                    Fun::Sin => interval::cos_sin(&t, prec).ok()?.1,
                    Fun::Exp => interval::exp(&t, prec).ok()?,
                    Fun::Log => {
                        if !mpf::gt(&t.lo, &Mpf::zero()) {
                            return None;
                        }
                        interval::log(&t, prec).ok()?
                    }
                    Fun::Abs => interval::abs(&t, prec),
                    _ => return None,
                }
            }
        };
        if !v.is_bounded() {
            return None;
        }
        self.values.insert(e.clone(), v.clone());
        Some(v)
    }
}

pub fn enclose(expr: &Expr, bounds: &[(Sym, Endpoint, Endpoint)], digits: u32) -> Option<Interval> {
    Walk { prec: digits_to_bits(digits).max(1), bounds, values: FxHashMap::default() }.visit(expr)
}
