use eqfind_core::expr::Special;
use eqfind_core::{Expr, Fun, Node};
use eqfind_native::libm;
use eqfind_repair::numeric;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    Scalar(f64),
    Column(Vec<f64>),
}

impl Default for Value {
    fn default() -> Value {
        Value::Scalar(0.)
    }
}

impl Value {
    #[inline]
    pub(crate) fn get(&self, row: usize) -> f64 {
        match self {
            Value::Scalar(v) => *v,
            Value::Column(v) => v[row],
        }
    }

    pub(crate) fn max_abs(&self) -> f64 {
        match self {
            Value::Scalar(v) => v.abs(),
            Value::Column(v) => eqfind_core::linalg::max_abs(v),
        }
    }

    fn buffer(&mut self) -> Vec<f64> {
        match std::mem::take(self) {
            Value::Column(mut v) => {
                v.clear();
                v
            }
            Value::Scalar(_) => Vec::new(),
        }
    }
}

pub(crate) fn map_into(out: &mut Value, a: &Value, f: impl Fn(f64) -> f64) {
    match a {
        Value::Scalar(a) => *out = Value::Scalar(f(*a)),
        Value::Column(a) => {
            let mut buffer = out.buffer();
            buffer.extend(a.iter().map(|&p| f(p)));
            *out = Value::Column(buffer);
        }
    }
}

pub(crate) fn zip_into(out: &mut Value, a: &Value, b: &Value, f: impl Fn(f64, f64) -> f64) {
    match (a, b) {
        (Value::Scalar(a), Value::Scalar(b)) => *out = Value::Scalar(f(*a, *b)),
        (Value::Scalar(a), Value::Column(b)) => {
            let mut buffer = out.buffer();
            buffer.extend(b.iter().map(|&q| f(*a, q)));
            *out = Value::Column(buffer);
        }
        (Value::Column(a), Value::Scalar(b)) => {
            let mut buffer = out.buffer();
            buffer.extend(a.iter().map(|&p| f(p, *b)));
            *out = Value::Column(buffer);
        }
        (Value::Column(a), Value::Column(b)) => {
            let mut buffer = out.buffer();
            buffer.extend(a.iter().zip(b).map(|(&p, &q)| f(p, q)));
            *out = Value::Column(buffer);
        }
    }
}

pub(crate) fn copy_into(out: &mut Value, values: &[f64]) {
    let mut buffer = out.buffer();
    buffer.extend_from_slice(values);
    *out = Value::Column(buffer);
}

pub(crate) fn update(out: &mut Value, b: &Value, f: impl Fn(f64, f64) -> f64) {
    match (&mut *out, b) {
        (Value::Scalar(a), Value::Scalar(b)) => *a = f(*a, *b),
        (Value::Scalar(a), Value::Column(b)) => *out = Value::Column(b.iter().map(|&q| f(*a, q)).collect()),
        (Value::Column(a), Value::Scalar(b)) => a.iter_mut().for_each(|p| *p = f(*p, *b)),
        (Value::Column(a), Value::Column(b)) => a.iter_mut().zip(b).for_each(|(p, &q)| *p = f(*p, q)),
    }
}

pub(crate) fn update2(out: &mut Value, b: &Value, c: &Value, f: impl Fn(f64, f64, f64) -> f64) {
    match (&mut *out, b, c) {
        (Value::Scalar(a), Value::Scalar(b), Value::Scalar(c)) => *a = f(*a, *b, *c),
        (Value::Column(a), _, _) => a.iter_mut().enumerate().for_each(|(i, p)| *p = f(*p, b.get(i), c.get(i))),
        (Value::Scalar(a), _, _) => {
            let rows = match (b, c) {
                (Value::Column(v), _) | (_, Value::Column(v)) => v.len(),
                _ => unreachable!("one of the operands is a column"),
            };
            *out = Value::Column((0..rows).map(|i| f(*a, b.get(i), c.get(i))).collect());
        }
    }
}

#[inline]
pub(crate) fn power_scalar(x: f64, e: f64) -> f64 {
    if e == -1. {
        1. / x
    } else if e == 0. {
        1.
    } else if e == 0.5 {
        x.sqrt()
    } else if e == 1. {
        x
    } else if e == 2. {
        x * x
    } else {
        libm::pow(x, e)
    }
}

pub(crate) fn power_into(out: &mut Value, base: &Value, exponent: &Value) {
    match exponent {
        Value::Scalar(e) => map_into(out, base, |x| power_scalar(x, *e)),
        Value::Column(_) => zip_into(out, base, exponent, libm::pow),
    }
}

pub(crate) fn function(f: Fun) -> Option<fn(f64) -> f64> {
    Some(match f {
        Fun::Sin => numeric::sin,
        Fun::Cos => numeric::cos,
        Fun::Tan => f64::tan,
        Fun::Exp => f64::exp,
        Fun::Log => f64::ln,
        Fun::Tanh => numeric::tanh,
        Fun::Sinh => f64::sinh,
        Fun::Cosh => f64::cosh,
        Fun::Atan => f64::atan,
        Fun::Asin => f64::asin,
        Fun::Acos => f64::acos,
        Fun::Asinh => libm::asinh,
        Fun::Acosh => libm::acosh,
        Fun::Atanh => libm::atanh,
        Fun::Abs => f64::abs,
        Fun::Sign | Fun::Floor | Fun::Ceiling => return None,
    })
}

#[inline]
pub(crate) fn derivative(function: Fun, x: f64, f: f64) -> f64 {
    match function {
        Fun::Sin => numeric::cos(x),
        Fun::Cos => -numeric::sin(x),
        Fun::Tan => 1. + f * f,
        Fun::Exp => f,
        Fun::Log => 1. / x,
        Fun::Tanh => 1. - f * f,
        Fun::Sinh => x.cosh(),
        Fun::Cosh => x.sinh(),
        Fun::Atan => 1. / (1. + x * x),
        Fun::Asin => 1. / (1. - x * x).sqrt(),
        Fun::Acos => -1. / (1. - x * x).sqrt(),
        Fun::Asinh => 1. / (1. + x * x).sqrt(),
        Fun::Acosh => 1. / (x * x - 1.).sqrt(),
        Fun::Atanh => 1. / (1. - x * x),
        Fun::Abs => libm::np_sign(x),
        Fun::Sign | Fun::Floor | Fun::Ceiling => unreachable!("not a function of the tape"),
    }
}

pub(crate) fn constant(e: &Expr) -> Option<f64> {
    let special = |which: fn(&Special) -> bool| e.any(&|n| matches!(n.node(), Node::Special(s) if which(s)));
    if e.has_special() && special(|s| matches!(s, Special::I | Special::Zoo)) {
        return None;
    }
    let value = e.to_f64();
    if value.is_nan() && !(e.has_special() && special(|s| matches!(s, Special::Nan))) {
        return None;
    }
    Some(value)
}

pub(crate) fn round_cents(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.2}").parse().expect("a decimal number")
}

#[inline]
pub(crate) fn round_scale(x: f64, scale: f64) -> f64 {
    (x * scale).round_ties_even() / scale
}

#[inline]
fn less(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

fn heapsort(v: &[f64], order: &mut [usize]) {
    let mut n = order.len();
    let at = |order: &[usize], i: usize| order[i - 1];
    let sift = |order: &mut [usize], tmp: usize, start: usize, n: usize| {
        let (mut i, mut j) = (start, start << 1);
        while j <= n {
            if j < n && less(v[at(order, j)], v[at(order, j + 1)]) {
                j += 1;
            }
            if !less(v[tmp], v[at(order, j)]) {
                break;
            }
            order[i - 1] = at(order, j);
            i = j;
            j += j;
        }
        order[i - 1] = tmp;
    };
    for l in (1..=n >> 1).rev() {
        let tmp = at(order, l);
        sift(order, tmp, l, n);
    }
    while n > 1 {
        let tmp = at(order, n);
        order[n - 1] = at(order, 1);
        n -= 1;
        sift(order, tmp, 1, n);
    }
}

pub(crate) fn argsort(v: &[f64]) -> Vec<usize> {
    const SMALL: usize = 15;
    let mut order: Vec<usize> = (0..v.len()).collect();
    if v.len() < 2 {
        return order;
    }
    let (mut lo, mut hi) = (0, v.len() - 1);
    let mut depth = 2 * v.len().ilog2() as i32;
    let mut stack: Vec<(usize, usize, i32)> = Vec::new();
    loop {
        if depth < 0 {
            heapsort(v, &mut order[lo..=hi]);
        } else {
            while hi - lo > SMALL {
                let mid = lo + ((hi - lo) >> 1);
                if less(v[order[mid]], v[order[lo]]) {
                    order.swap(mid, lo);
                }
                if less(v[order[hi]], v[order[mid]]) {
                    order.swap(hi, mid);
                }
                if less(v[order[mid]], v[order[lo]]) {
                    order.swap(mid, lo);
                }
                let pivot = v[order[mid]];
                let (mut i, mut j) = (lo, hi - 1);
                order.swap(mid, j);
                loop {
                    i += 1;
                    while less(v[order[i]], pivot) {
                        i += 1;
                    }
                    j -= 1;
                    while less(pivot, v[order[j]]) {
                        j -= 1;
                    }
                    if i >= j {
                        break;
                    }
                    order.swap(i, j);
                }
                order.swap(i, hi - 1);
                depth -= 1;
                if i - lo < hi - i {
                    stack.push((i + 1, hi, depth));
                    hi = i - 1;
                } else {
                    stack.push((lo, i - 1, depth));
                    lo = i + 1;
                }
            }
            for i in lo + 1..=hi {
                let moved = order[i];
                let mut j = i;
                while j > lo && less(v[moved], v[order[j - 1]]) {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = moved;
            }
        }
        match stack.pop() {
            Some(next) => (lo, hi, depth) = next,
            None => return order,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argsort_orders_ties() {
        let keys: Vec<f64> = [3., 1., 2., 1., 1., 2., 3., 0.].repeat(5);
        assert_eq!(argsort(&keys)[..10], [39, 31, 7, 23, 15, 36, 35, 33, 28, 27]);
    }

    #[test]
    fn cents_round_to_two_decimals() {
        for (x, expected) in [
            (0.125, 0.12),
            (0.375, 0.38),
            (0.625, 0.62),
            (2.675, 2.67),
            (1.005, 1.0),
            (0.045, 0.04),
            (-0.125, -0.12),
            (19.995, 20.0),
            (0.02, 0.02),
            (7.4350000000000005, 7.44),
            (-4.56789, -4.57),
        ] {
            assert_eq!(round_cents(x).to_bits(), f64::to_bits(expected), "{x}");
        }
    }

    #[test]
    fn powers_use_scalar_shortcuts_only_for_scalar_exponent() {
        let mut out = Value::default();
        power_into(&mut out, &Value::Column(vec![3., 0.25]), &Value::Scalar(0.5));
        assert_eq!(out, Value::Column(vec![3f64.sqrt(), 0.5]));
        power_into(&mut out, &Value::Scalar(3.), &Value::Column(vec![2., -1.]));
        assert_eq!(out, Value::Column(vec![9., 1. / 3.]));
        power_into(&mut out, &Value::Scalar(f64::NAN), &Value::Scalar(0.));
        assert_eq!(out, Value::Scalar(1.));
    }

    #[test]
    fn constants_off_the_real_line_have_no_float() {
        let parse = |text: &str| eqfind_core::expr::parse(text).unwrap();
        assert_eq!(constant(&parse("3/4")), Some(0.75));
        assert_eq!(constant(&(Expr::float(2.5) * Expr::pi())), Some(2.5 * std::f64::consts::PI));
        assert_eq!(constant(&Expr::special(Special::I)), None);
        assert_eq!(constant(&Expr::special(Special::Inf)), Some(f64::INFINITY));
        assert!(constant(&Expr::nan()).is_some_and(f64::is_nan));
    }
}
