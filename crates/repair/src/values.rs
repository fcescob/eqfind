use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};
use std::rc::Rc;

use eqfind_core::expr::Special;
use eqfind_core::{Expr, Fun, Mat, Node};
use eqfind_native::libm;

use crate::numeric::{clip, copysign, cos, pow, power_scalar, sin, tanh};

pub type Column = Rc<[f64]>;

#[derive(Clone, Debug)]
pub enum Value {
    Scalar(f64),
    Column(Column),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported;

pub struct Values {
    order: Vec<(Expr, Column)>,
    index: HashMap<u64, Vec<u32>>,
}

impl Values {
    pub fn new(x: &Mat) -> Values {
        let mut values = Values { order: Vec::new(), index: HashMap::new() };
        for (j, column) in x.columns().into_iter().enumerate() {
            values.insert(Expr::sym(j), column.into());
        }
        values
    }

    pub fn get(&self, e: &Expr) -> Option<&Column> {
        let found = self.index.get(&e.structural_hash())?.iter().find(|&&i| self.order[i as usize].0 == *e)?;
        Some(&self.order[*found as usize].1)
    }

    fn insert(&mut self, e: Expr, v: Column) {
        self.index.entry(e.structural_hash()).or_default().push(self.order.len() as u32);
        self.order.push((e, v));
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Expr, &Column)> {
        self.order.iter().map(|(e, v)| (e, v))
    }
}

pub(crate) fn unary(f: Fun) -> Option<fn(f64) -> f64> {
    Some(match f {
        Fun::Sin => sin,
        Fun::Cos => cos,
        Fun::Tan => f64::tan,
        Fun::Atan => f64::atan,
        Fun::Tanh => tanh,
        Fun::Exp => f64::exp,
        Fun::Log => f64::ln,
        Fun::Abs => f64::abs,
        Fun::Sign => libm::np_sign,
        Fun::Sinh => f64::sinh,
        Fun::Cosh => f64::cosh,
        Fun::Asin => f64::asin,
        Fun::Acos => f64::acos,
        Fun::Asinh => libm::asinh,
        Fun::Atanh => libm::atanh,
        Fun::Acosh | Fun::Floor | Fun::Ceiling => return None,
    })
}

fn constant(e: &Expr) -> Result<f64, Unsupported> {
    let special = |which: fn(&Special) -> bool| e.any(&|n| matches!(n.node(), Node::Special(s) if which(s)));
    if e.has_special() && special(|s| matches!(s, Special::I | Special::Zoo)) {
        return Err(Unsupported);
    }
    let value = e.to_f64();
    if value.is_nan() && !(e.has_special() && special(|s| matches!(s, Special::Nan))) {
        return Err(Unsupported);
    }
    Ok(value)
}

fn zip(a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) -> Column {
    a.iter().zip(b).map(|(&p, &q)| f(p, q)).collect()
}

fn map(a: &[f64], f: impl Fn(f64) -> f64) -> Column {
    a.iter().map(|&p| f(p)).collect()
}

impl Value {
    fn add(&self, other: &Value) -> Value {
        match (self, other) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(a + b),
            (Value::Scalar(a), Value::Column(b)) => Value::Column(map(b, |q| a + q)),
            (Value::Column(a), Value::Scalar(b)) => Value::Column(map(a, |p| p + b)),
            (Value::Column(a), Value::Column(b)) => Value::Column(zip(a, b, |p, q| p + q)),
        }
    }

    pub(crate) fn mul(&self, other: &Value) -> Value {
        match (self, other) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(a * b),
            (Value::Scalar(a), Value::Column(b)) => Value::Column(map(b, |q| a * q)),
            (Value::Column(a), Value::Scalar(b)) => Value::Column(map(a, |p| p * b)),
            (Value::Column(a), Value::Column(b)) => Value::Column(zip(a, b, |p, q| p * q)),
        }
    }

    fn power(&self, exponent: &Value) -> Value {
        match (self, exponent) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(pow(*a, *b)),
            (Value::Scalar(a), Value::Column(b)) => Value::Column(map(b, |q| pow(*a, q))),
            (Value::Column(a), Value::Scalar(b)) => {
                let mut out = a.to_vec();
                power_scalar(&mut out, *b);
                Value::Column(out.into())
            }
            (Value::Column(a), Value::Column(b)) => Value::Column(zip(a, b, pow)),
        }
    }
}

pub fn eval(e: &Expr, values: &mut Values) -> Result<Value, Unsupported> {
    if let Some(v) = values.get(e) {
        return Ok(Value::Column(v.clone()));
    }
    if e.is_constant() {
        return constant(e).map(Value::Scalar);
    }
    let value = match e.node() {
        Node::Add(args) => {
            let mut total = Value::Scalar(0.);
            let mut parts = Vec::with_capacity(args.len());
            for a in args.iter() {
                parts.push(eval(a, values)?);
            }
            for part in &parts {
                total = total.add(part);
            }
            total
        }
        Node::Mul(args) => {
            let mut parts = Vec::with_capacity(args.len());
            for a in args.iter() {
                parts.push(eval(a, values)?);
            }
            let mut product = parts[0].clone();
            for part in &parts[1..] {
                product = product.mul(part);
            }
            product
        }
        Node::Pow(base, exponent) => {
            let base = eval(base, values)?;
            let exponent = eval(exponent, values)?;
            base.power(&exponent)
        }
        Node::Fun(f, a) => {
            let argument = eval(a, values)?;
            let f = unary(*f).ok_or(Unsupported)?;
            match argument {
                Value::Scalar(v) => Value::Scalar(f(v)),
                Value::Column(v) => Value::Column(map(&v, f)),
            }
        }
        _ => return Err(Unsupported),
    };
    match &value {
        Value::Column(v) => values.insert(e.clone(), v.clone()),
        Value::Scalar(_) => {}
    }
    Ok(value)
}

pub(crate) fn inverse(f: Fun, desired: &[f64], old: &[f64]) -> Option<Column> {
    Some(match f {
        Fun::Sin | Fun::Cos => {
            let shift = if f == Fun::Cos { FRAC_PI_2 } else { 0. };
            zip(desired, old, |want, old| {
                let angle = old + shift;
                let mut phase = clip(want, -1., 1.).asin();
                if !(cos(angle) >= 0.) {
                    phase = PI - phase;
                }
                phase + 2. * PI * ((angle - phase) / (2. * PI)).round_ties_even() - shift
            })
        }
        Fun::Tan => zip(desired, old, |want, old| {
            let phase = want.atan();
            phase + PI * ((old - phase) / PI).round_ties_even()
        }),
        Fun::Abs => zip(desired, old, copysign),
        Fun::Cosh => zip(desired, old, |want, old| copysign(libm::acosh(want), old)),
        Fun::Tanh => map(desired, |want| libm::atanh(clip(want, -1. + 1e-14, 1. - 1e-14))),
        Fun::Log => map(desired, f64::exp),
        Fun::Exp => map(desired, f64::ln),
        Fun::Atan => map(desired, f64::tan),
        Fun::Sinh => map(desired, libm::asinh),
        Fun::Asin => map(desired, sin),
        Fun::Acos => map(desired, cos),
        Fun::Asinh => map(desired, f64::sinh),
        Fun::Atanh => map(desired, tanh),
        Fun::Sign | Fun::Acosh | Fun::Floor | Fun::Ceiling => return None,
    })
}
