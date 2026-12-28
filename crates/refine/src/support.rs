pub(crate) use eqfind_core::linalg::argsort_quick as argsort;
use eqfind_core::{Expr, Fun, Node, Num};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fpe;

#[inline]
pub(crate) fn power(x: f64, e: f64) -> f64 {
    if e == 2. {
        x * x
    } else if e == 0.5 {
        x.sqrt()
    } else if e == -1. {
        1. / x
    } else {
        x.powf(e)
    }
}

#[inline]
pub(crate) fn finite(values: &[f64]) -> Result<(), Fpe> {
    if values.iter().fold(true, |ok, v| ok & v.is_finite()) { Ok(()) } else { Err(Fpe) }
}

pub(crate) enum Value<'a> {
    Scalar(f64),
    Column(&'a [f64]),
    Vector(Vec<f64>),
}

impl Value<'_> {
    pub(crate) fn get(&self, i: usize) -> f64 {
        match self {
            Value::Scalar(x) => *x,
            Value::Column(c) => c[i],
            Value::Vector(v) => v[i],
        }
    }
}

fn unary<'a>(a: Value<'a>, n: usize, f: impl Fn(f64) -> f64) -> Result<Value<'a>, Fpe> {
    match a {
        Value::Scalar(x) => {
            let y = f(x);
            if y.is_finite() { Ok(Value::Scalar(y)) } else { Err(Fpe) }
        }
        Value::Column(c) => {
            let out: Vec<f64> = c.iter().map(|&x| f(x)).collect();
            finite(&out).map(|()| Value::Vector(out))
        }
        Value::Vector(mut v) => {
            debug_assert_eq!(v.len(), n);
            for x in &mut v {
                *x = f(*x);
            }
            finite(&v).map(|()| Value::Vector(v))
        }
    }
}

fn binary<'a>(a: Value<'a>, b: &Value<'_>, n: usize, f: impl Fn(f64, f64) -> f64) -> Result<Value<'a>, Fpe> {
    if let (Value::Scalar(x), Value::Scalar(y)) = (&a, b) {
        let z = f(*x, *y);
        return if z.is_finite() { Ok(Value::Scalar(z)) } else { Err(Fpe) };
    }
    let out = match a {
        Value::Vector(mut v) => {
            for (i, x) in v.iter_mut().enumerate() {
                *x = f(*x, b.get(i));
            }
            v
        }
        a => (0..n).map(|i| f(a.get(i), b.get(i))).collect(),
    };
    finite(&out).map(|()| Value::Vector(out))
}

pub(crate) fn evaluate<'a>(expr: &Expr, columns: &'a [Vec<f64>], n: usize) -> Result<Value<'a>, Fpe> {
    if expr.has_special() {
        return Err(Fpe);
    }
    walk(expr, columns, n)
}

fn walk<'a>(expr: &Expr, columns: &'a [Vec<f64>], n: usize) -> Result<Value<'a>, Fpe> {
    match expr.node() {
        Node::Num(x) => Ok(Value::Scalar(x.to_f64())),
        Node::Sym(s) => match s.input().and_then(|i| columns.get(i)) {
            Some(c) => Ok(Value::Column(c)),
            None => Err(Fpe),
        },
        Node::Pi => Ok(Value::Scalar(std::f64::consts::PI)),
        Node::E => Ok(Value::Scalar(std::f64::consts::E)),
        Node::Special(_) => Err(Fpe),
        Node::Add(args) => {
            let mut total = walk(&args[0], columns, n)?;
            for a in &args[1..] {
                total = binary(total, &walk(a, columns, n)?, n, |x, y| x + y)?;
            }
            Ok(total)
        }
        Node::Mul(args) => {
            let (mut top, mut bottom): (Option<Value>, Option<Value>) = (None, None);
            let times = |acc: &mut Option<Value<'a>>, v: Value<'a>| -> Result<(), Fpe> {
                *acc = Some(match acc.take() {
                    Some(a) => binary(a, &v, n, |x, y| x * y)?,
                    None => v,
                });
                Ok(())
            };
            for a in args.iter() {
                match a.node() {
                    Node::Pow(b, x) if x.as_rat().is_some_and(|r| r.is_negative()) => {
                        let r = -x.as_rat().unwrap();
                        let base = walk(b, columns, n)?;
                        let v = if r.is_one() { base } else { rational_power(base, n, r.to_f64())? };
                        times(&mut bottom, v)?;
                    }
                    _ => times(&mut top, walk(a, columns, n)?)?,
                }
            }
            match (top, bottom) {
                (Some(t), Some(b)) => binary(t, &b, n, |x, y| x / y),
                (Some(t), None) => Ok(t),
                (None, Some(b)) => binary(Value::Scalar(1.), &b, n, |x, y| x / y),
                (None, None) => Ok(Value::Scalar(1.)),
            }
        }
        Node::Pow(b, x) => {
            let base = walk(b, columns, n)?;
            match x.as_num() {
                Some(Num::Rat(r)) if r.denom() <= 2 && r.numer() == -1 => {
                    let den = if r.is_integer() { base } else { rational_power(base, n, 0.5)? };
                    binary(Value::Scalar(1.), &den, n, |x, y| x / y)
                }
                Some(e) => rational_power(base, n, e.to_f64()),
                None => {
                    let exponent = walk(x, columns, n)?;
                    if let Value::Scalar(e) = exponent {
                        return unary(base, n, |x| power(x, e));
                    }
                    binary(base, &exponent, n, f64::powf)
                }
            }
        }
        Node::Fun(f, a) => {
            let f: Fun = *f;
            unary(walk(a, columns, n)?, n, |x| f.apply(x))
        }
    }
}

fn rational_power(base: Value<'_>, n: usize, e: f64) -> Result<Value<'_>, Fpe> {
    unary(base, n, |x| power(x, e))
}

#[cfg(test)]
mod tests {
    use super::argsort;

    #[test]
    fn argsort_orders_ties_deterministically() {
        let mut sparse = [0.; 84];
        (sparse[5], sparse[40]) = (-3., -2.);
        let cases: [(&[f64], &[usize]); 3] = [
            (
                &[2., 0., 0., 0., 0., 2., 2., 1., 0., 0., 0., 1., 1., 1., 0., 0., 2., 2., 0., 0., 1., 1., 2.],
                &[8, 14, 10, 9, 15, 19, 18, 4, 3, 2, 1, 7, 21, 12, 13, 20, 11, 0, 16, 6, 5, 17, 22],
            ),
            (
                &[
                    2., 1., 1., 2., 2., 0., 2., 3., 3., 3., 1., 1., 2., 2., 2., 3., 1., 3., 0., 0., 3., 3., 1., 0., 1., 0., 3., 2., 2., 0., 1., 0., 3., 1., 0.,
                    1., 2., 2., 1., 1.,
                ],
                &[
                    19, 34, 31, 5, 29, 25, 23, 18, 35, 33, 30, 24, 22, 38, 16, 39, 1, 2, 11, 10, 14, 37, 36, 3, 4, 6, 28, 27, 12, 13, 0, 26, 7, 8, 9, 32, 21,
                    20, 17, 15,
                ],
            ),
            (
                &sparse,
                &[
                    5, 40, 60, 59, 58, 57, 56, 55, 54, 53, 0, 51, 50, 49, 48, 47, 46, 45, 44, 61, 52, 63, 64, 81, 80, 79, 78, 77, 76, 75, 74, 73, 72, 71, 70,
                    69, 68, 67, 66, 65, 62, 43, 41, 82, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 4, 3, 2, 1, 19, 42, 20, 22, 39, 38, 37, 36, 35, 34, 33,
                    32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 21, 83,
                ],
            ),
        ];
        for (keys, order) in cases {
            assert_eq!(argsort(keys), order);
        }
    }
}
