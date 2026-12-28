use std::fmt;
use std::sync::Arc;

use eqfind_core::{Expr, Fun};
use rustc_hash::FxHashMap;

use super::tree::Tree;
use crate::libm::{acosh, asinh, atanh, np_power, np_sign, np_tanh};
use crate::token::{Token, parse_rational};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalError {
    Value(&'static str),
    Arithmetic(&'static str),
    Complex,
    Singular,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::Value(what) | EvalError::Arithmetic(what) => f.write_str(what),
            EvalError::Complex => f.write_str("a complex number where a real one is required"),
            EvalError::Singular => f.write_str("singular matrix"),
        }
    }
}

impl std::error::Error for EvalError {}

const EXTREME: EvalError = EvalError::Value("extreme token");
const POWER: EvalError = EvalError::Value("not a small fixed power");
const ZERO_DIVISION: EvalError = EvalError::Arithmetic("float division by zero");

#[derive(Clone, Debug)]
pub(crate) enum Value {
    Float(f64),
    Scalar(f64),
    Array(Arc<[f64]>),
    Complex,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arith {
    Add,
    Sub,
    Mul,
    Div,
}

impl Arith {
    #[inline]
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Arith::Add => a + b,
            Arith::Sub => a - b,
            Arith::Mul => a * b,
            Arith::Div => a / b,
        }
    }
}

fn map(a: &[f64], f: impl Fn(f64) -> f64) -> Value {
    Value::Array(a.iter().map(|&v| f(v)).collect())
}

fn arith(op: Arith, a: &Value, b: &Value) -> Result<Value, EvalError> {
    Ok(match (a, b) {
        (Value::Complex, _) | (_, Value::Complex) => Value::Complex,
        (Value::Float(u), Value::Float(v)) => {
            if op == Arith::Div && *v == 0. {
                return Err(ZERO_DIVISION);
            }
            Value::Float(op.apply(*u, *v))
        }
        (Value::Float(u) | Value::Scalar(u), Value::Float(v) | Value::Scalar(v)) => Value::Scalar(op.apply(*u, *v)),
        (Value::Array(u), Value::Float(v) | Value::Scalar(v)) => map(u, |x| op.apply(x, *v)),
        (Value::Float(u) | Value::Scalar(u), Value::Array(v)) => map(v, |x| op.apply(*u, x)),
        (Value::Array(u), Value::Array(v)) => Value::Array(u.iter().zip(v.iter()).map(|(&x, &y)| op.apply(x, y)).collect()),
    })
}

fn odd_integer(x: f64) -> bool {
    x.rem_euclid(2.) == 1.
}

fn float_pow(v: f64, w: f64) -> Result<Value, EvalError> {
    if w == 0. {
        return Ok(Value::Float(1.));
    }
    if v.is_nan() {
        return Ok(Value::Float(v));
    }
    if w.is_nan() {
        return Ok(Value::Float(if v == 1. { 1. } else { w }));
    }
    if w.is_infinite() {
        let magnitude = v.abs();
        return Ok(Value::Float(if magnitude == 1. {
            1.
        } else if (w > 0.) == (magnitude > 1.) {
            f64::INFINITY
        } else {
            0.
        }));
    }
    if v.is_infinite() {
        let odd = odd_integer(w);
        return Ok(Value::Float(if w > 0. {
            if odd { v } else { v.abs() }
        } else if odd {
            0f64.copysign(v)
        } else {
            0.
        }));
    }
    if v == 0. {
        if w < 0. {
            return Err(EvalError::Arithmetic("0.0 cannot be raised to a negative power"));
        }
        return Ok(Value::Float(if odd_integer(w) { v } else { 0. }));
    }
    let mut base = v;
    let mut negate = false;
    if v < 0. {
        if w != w.floor() {
            return Ok(Value::Complex);
        }
        base = -v;
        negate = odd_integer(w);
    }
    if base == 1. {
        return Ok(Value::Float(if negate { -1. } else { 1. }));
    }
    let power = base.powf(w);
    if power.is_infinite() {
        return Err(EvalError::Arithmetic("Result too large"));
    }
    Ok(Value::Float(if negate { -power } else { power }))
}

fn power(a: &Value, e: &Value) -> Result<Value, EvalError> {
    Ok(match (a, e) {
        (Value::Complex, _) | (_, Value::Complex) => Value::Complex,
        (Value::Float(u), Value::Float(v)) => return float_pow(*u, *v),
        (Value::Float(u) | Value::Scalar(u), Value::Float(v) | Value::Scalar(v)) => Value::Scalar(u.powf(*v)),
        (Value::Array(u), Value::Float(v) | Value::Scalar(v)) => {
            let mut out = Vec::with_capacity(u.len());
            np_power(u, *v, &mut out);
            Value::Array(out.into())
        }
        (_, Value::Array(_)) => return Err(POWER),
    })
}

fn function(a: &Value, f: impl Fn(f64) -> f64) -> Value {
    match a {
        Value::Float(u) | Value::Scalar(u) => Value::Scalar(f(*u)),
        Value::Array(u) => map(u, f),
        Value::Complex => Value::Complex,
    }
}

fn same(a: &Value, f: impl Fn(f64) -> f64) -> Value {
    match a {
        Value::Float(u) => Value::Float(f(*u)),
        Value::Scalar(u) => Value::Scalar(f(*u)),
        Value::Array(u) => map(u, f),
        Value::Complex => Value::Complex,
    }
}

fn fixed_power(exponent_tree: &Tree, b: &Value) -> Result<f64, EvalError> {
    if !exponent_tree.axes().is_empty() {
        return Err(POWER);
    }
    let value = match b {
        Value::Float(v) | Value::Scalar(v) => *v,
        Value::Complex => return Err(EvalError::Complex),
        Value::Array(_) => return Err(POWER),
    };
    if !(1e-4 < value.abs() && value.abs() <= 12.) {
        return Err(POWER);
    }
    Ok(value)
}

const CACHE: usize = 2048;

pub(crate) struct Numeric {
    columns: Vec<Arc<[f64]>>,
    cache: FxHashMap<Tree, Value>,
}

impl Numeric {
    pub(crate) fn new(columns: Vec<Arc<[f64]>>) -> Numeric {
        Numeric { columns, cache: FxHashMap::default() }
    }

    pub(crate) fn evaluate(&mut self, t: &Tree) -> Result<Value, EvalError> {
        if let Some(value) = self.cache.get(t) {
            return Ok(value.clone());
        }
        let value = self.compute(t)?;
        if self.cache.len() >= CACHE {
            self.cache.clear();
        }
        self.cache.insert(t.clone(), value.clone());
        Ok(value)
    }

    fn compute(&mut self, t: &Tree) -> Result<Value, EvalError> {
        let op = t.op();
        if let Some(column) = t.var() {
            return self.columns.get(column).cloned().map(Value::Array).ok_or(EvalError::Value("unbound variable"));
        }
        match op {
            Token::Pi => return Ok(Value::Float(std::f64::consts::PI)),
            Token::E => return Ok(Value::Float(std::f64::consts::E)),
            Token::AddOpen | Token::MulOpen => {
                let add = *op == Token::AddOpen;
                let mut z = Value::Float(if add { 0. } else { 1. });
                let mut first = true;
                for child in t.pos() {
                    let a = self.evaluate(child)?;
                    z = if first && !add { a } else { arith(if add { Arith::Add } else { Arith::Mul }, &z, &a)? };
                    first = false;
                }
                for child in t.neg() {
                    let a = self.evaluate(child)?;
                    z = arith(if add { Arith::Sub } else { Arith::Div }, &z, &a)?;
                }
                return Ok(z);
            }
            _ => {}
        }
        if t.pos().is_empty() {
            let Token::Literal(literal) = op else {
                return Err(EvalError::Value("could not convert string to float"));
            };
            let v = literal.float().ok_or(EvalError::Value("could not convert string to float"))?;
            if v.abs() > 1e8 {
                return Err(EXTREME);
            }
            return Ok(Value::Scalar(v));
        }
        let a = self.evaluate(&t.pos()[0])?;
        if t.pos().len() == 2 {
            let b = self.evaluate(&t.pos()[1])?;
            return match op {
                Token::Add => arith(Arith::Add, &a, &b),
                Token::Sub => arith(Arith::Sub, &a, &b),
                Token::Mul => arith(Arith::Mul, &a, &b),
                Token::Div => arith(Arith::Div, &a, &b),
                _ => {
                    let exponent = fixed_power(&t.pos()[1], &b)?;
                    if *op != Token::Rootn {
                        return power(&a, &b);
                    }
                    let inverse = arith(Arith::Div, &Value::Float(1.), &b)?;
                    if exponent.fract() == 0. && (exponent as i64) % 2 != 0 {
                        let sign = function(&a, np_sign);
                        let magnitude = power(&same(&a, f64::abs), &inverse)?;
                        return arith(Arith::Mul, &sign, &magnitude);
                    }
                    power(&a, &inverse)
                }
            };
        }
        Ok(match op {
            Token::Inv => arith(Arith::Div, &Value::Float(1.), &a)?,
            Token::Neg => same(&a, |v| -v),
            Token::Abs => same(&a, f64::abs),
            Token::Sin => function(&a, f64::sin),
            Token::Cos => function(&a, f64::cos),
            Token::Exp => function(&a, f64::exp),
            Token::Tan => function(&a, f64::tan),
            Token::Log => function(&a, f64::ln),
            Token::Asin => function(&a, f64::asin),
            Token::Acos => function(&a, f64::acos),
            Token::Atan => function(&a, f64::atan),
            Token::Sinh => function(&a, f64::sinh),
            Token::Cosh => function(&a, f64::cosh),
            Token::Tanh => function(&a, np_tanh),
            Token::Asinh => function(&a, asinh),
            Token::Acosh => function(&a, acosh),
            Token::Atanh => function(&a, atanh),
            _ => return Err(EvalError::Value("no such function")),
        })
    }
}

pub(crate) struct Symbolic<'a> {
    inputs: &'a [Expr],
    cache: FxHashMap<Tree, Expr>,
}

impl<'a> Symbolic<'a> {
    pub(crate) fn new(inputs: &'a [Expr]) -> Symbolic<'a> {
        Symbolic { inputs, cache: FxHashMap::default() }
    }

    pub(crate) fn evaluate(&mut self, t: &Tree) -> Result<Expr, EvalError> {
        if let Some(value) = self.cache.get(t) {
            return Ok(value.clone());
        }
        let value = self.compute(t)?;
        if self.cache.len() >= CACHE {
            self.cache.clear();
        }
        self.cache.insert(t.clone(), value.clone());
        Ok(value)
    }

    fn compute(&mut self, t: &Tree) -> Result<Expr, EvalError> {
        let op = t.op();
        if let Some(column) = t.var() {
            return self.inputs.get(column).cloned().ok_or(EvalError::Value("unbound variable"));
        }
        match op {
            Token::Pi => return Ok(Expr::pi()),
            Token::E => return Ok(Expr::e()),
            Token::AddOpen | Token::MulOpen => {
                let add = *op == Token::AddOpen;
                let mut z = Expr::int(if add { 0 } else { 1 });
                for child in t.pos() {
                    let a = self.evaluate(child)?;
                    z = if add { z + a } else { z * a };
                }
                for child in t.neg() {
                    let a = self.evaluate(child)?;
                    z = if add { z - a } else { z / a };
                }
                return Ok(z);
            }
            _ => {}
        }
        if t.pos().is_empty() {
            let Token::Literal(literal) = op else {
                return Err(EvalError::Value("could not convert string to float"));
            };
            let v = literal.float().ok_or(EvalError::Value("could not convert string to float"))?;
            if v.abs() > 1e8 {
                return Err(EXTREME);
            }
            return Ok(match parse_rational(literal.as_str()) {
                Some((p, q)) => Expr::rat(p, q),
                None => Expr::float(v),
            });
        }
        let a = self.evaluate(&t.pos()[0])?;
        if t.pos().len() == 2 {
            let b = self.evaluate(&t.pos()[1])?;
            return Ok(match op {
                Token::Add => a + b,
                Token::Sub => a - b,
                Token::Mul => a * b,
                Token::Div => a / b,
                _ => {
                    if !t.pos()[1].axes().is_empty() {
                        return Err(POWER);
                    }
                    let exponent = b.to_f64();
                    if !(1e-4 < exponent.abs() && exponent.abs() <= 12.) {
                        return Err(POWER);
                    }
                    if *op != Token::Rootn {
                        a.pow(&b)
                    } else if exponent.fract() == 0. && (exponent as i64) % 2 != 0 {
                        a.sign() * a.abs().pow(&b.recip())
                    } else {
                        a.pow(&b.recip())
                    }
                }
            });
        }
        Ok(match op {
            Token::Inv => a.recip(),
            Token::Neg => -a,
            Token::Abs => a.abs(),
            Token::Sin => a.apply(Fun::Sin),
            Token::Cos => a.apply(Fun::Cos),
            Token::Exp => a.apply(Fun::Exp),
            Token::Tan => a.apply(Fun::Tan),
            Token::Log => a.apply(Fun::Log),
            Token::Asin => a.apply(Fun::Asin),
            Token::Acos => a.apply(Fun::Acos),
            Token::Atan => a.apply(Fun::Atan),
            Token::Sinh => a.apply(Fun::Sinh),
            Token::Cosh => a.apply(Fun::Cosh),
            Token::Tanh => a.apply(Fun::Tanh),
            Token::Asinh => a.apply(Fun::Asinh),
            Token::Acosh => a.apply(Fun::Acosh),
            Token::Atanh => a.apply(Fun::Atanh),
            _ => return Err(EvalError::Value("no such function")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::parse_program;

    fn value(text: &str) -> Result<Value, EvalError> {
        let tree = Tree::parse(&parse_program(&text.split_whitespace().collect::<Vec<_>>()), 1).unwrap();
        Numeric::new(vec![vec![-2., 0.5, 3.].into()]).evaluate(&tree)
    }

    #[test]
    fn scalar_floats_raise_on_invalid_domain() {
        assert_eq!(value("inv <add> np.pi <sub> np.pi </add>").unwrap_err(), ZERO_DIVISION);
        assert_eq!(value("/ np.e - np.pi np.pi").unwrap_err(), ZERO_DIVISION);
        assert!(matches!(value("inv - 2 2").unwrap(), Value::Scalar(v) if v == f64::INFINITY));
        assert!(matches!(value("pow neg np.pi np.e").unwrap(), Value::Complex));
        assert!(matches!(value("pow neg 3 0.5").unwrap(), Value::Scalar(v) if v.is_nan()));
        assert!(matches!(value("pow np.e np.e").unwrap(), Value::Float(v) if (v - 15.154262241479262).abs() < 1e-12));
        assert!(matches!(value("sin np.pi").unwrap(), Value::Scalar(_)));
    }

    #[test]
    fn powers_are_small_and_fixed() {
        assert_eq!(value("pow x1 x1").unwrap_err(), POWER);
        assert_eq!(value("pow x1 13").unwrap_err(), POWER);
        assert_eq!(value("pow x1 0.0001").unwrap_err(), POWER);
        assert_eq!(value("* x1 1e9").unwrap_err(), EXTREME);
        let Value::Array(cube_root) = value("rootn x1 3").unwrap() else { panic!() };
        assert_eq!(cube_root[0], -(2f64.powf(1. / 3.)));
        let Value::Array(square_root) = value("rootn x1 2").unwrap() else { panic!() };
        assert!(square_root[0].is_nan());
        assert_eq!(square_root[1], 0.5f64.sqrt());
    }
}
