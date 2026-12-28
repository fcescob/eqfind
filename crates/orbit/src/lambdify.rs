use eqfind_core::expr::Special;
use eqfind_core::{Columns, Expr, Fun, Node, Num, Rat};
use eqfind_native::libm;
use eqfind_repair::numeric;

use crate::support::{Value, map_into, power_scalar, update, zip_into};

fn function(f: Fun) -> fn(f64) -> f64 {
    match f {
        Fun::Exp => f64::exp,
        Fun::Log => f64::ln,
        Fun::Sin => numeric::sin,
        Fun::Cos => numeric::cos,
        Fun::Tan => f64::tan,
        Fun::Asin => f64::asin,
        Fun::Acos => f64::acos,
        Fun::Atan => f64::atan,
        Fun::Sinh => f64::sinh,
        Fun::Cosh => f64::cosh,
        Fun::Tanh => numeric::tanh,
        Fun::Asinh => libm::asinh,
        Fun::Acosh => libm::acosh,
        Fun::Atanh => libm::atanh,
        Fun::Abs => f64::abs,
        Fun::Sign => libm::np_sign,
        Fun::Floor => f64::floor,
        Fun::Ceiling => f64::ceil,
    }
}

fn power(base: &Value, exponent: &Value) -> Value {
    let mut out = Value::default();
    match (base, exponent) {
        (Value::Scalar(b), Value::Scalar(e)) => out = Value::Scalar(libm::pow(*b, *e)),
        (Value::Column(_), Value::Scalar(e)) => map_into(&mut out, base, |x| power_scalar(x, *e)),
        (_, Value::Column(_)) => zip_into(&mut out, base, exponent, libm::pow),
    }
    out
}

struct Printer<'a> {
    columns: &'a Columns,
}

impl Printer<'_> {
    fn value(&self, e: &Expr) -> Value {
        match e.node() {
            Node::Num(n) => Value::Scalar(n.to_f64()),
            Node::Sym(s) => match s.input().filter(|i| *i < self.columns.dimension()) {
                Some(input) => Value::Column(self.columns.col(input).to_vec()),
                None => Value::Scalar(f64::NAN),
            },
            Node::Pi => Value::Scalar(std::f64::consts::PI),
            Node::E => Value::Scalar(std::f64::consts::E),
            Node::Special(s) => Value::Scalar(match s {
                Special::Inf => f64::INFINITY,
                Special::NegInf => f64::NEG_INFINITY,
                Special::Nan | Special::Zoo | Special::I => f64::NAN,
            }),
            Node::Add(_) => {
                let terms = e.as_ordered_terms();
                let mut total = self.value(&terms[0]);
                for term in &terms[1..] {
                    update(&mut total, &self.value(term), |a, b| a + b);
                }
                total
            }
            Node::Mul(args) => self.product(e, args),
            Node::Pow(base, exponent) => self.power(base, exponent),
            Node::Fun(f, argument) => {
                let mut out = Value::default();
                map_into(&mut out, &self.value(argument), function(*f));
                out
            }
        }
    }

    fn power(&self, base: &Expr, exponent: &Expr) -> Value {
        let base = self.value(base);
        let mut out = Value::default();
        match exponent.as_rat() {
            Some(r) if r == Rat::HALF => map_into(&mut out, &base, f64::sqrt),
            Some(r) if -r == Rat::HALF => map_into(&mut out, &base, |x| 1. / x.sqrt()),
            _ => out = power(&base, &self.value(exponent)),
        }
        out
    }

    fn product(&self, e: &Expr, args: &[Expr]) -> Value {
        let negative = args[0].as_num().is_some_and(Num::is_negative);
        let positive = if negative {
            let coefficient = -args[0].as_num().expect("a numeric coefficient");
            let mut rest = args[1..].to_vec();
            if !coefficient.is_one() {
                rest.insert(0, Expr::num(coefficient));
            }
            if rest.len() == 1 { rest.pop().expect("one factor") } else { Expr::raw(Node::Mul(rest.into())) }
        } else {
            e.clone()
        };
        let (mut top, mut bottom): (Option<Value>, Option<Value>) = (None, None);
        let times = |side: &mut Option<Value>, factor: Value| match side {
            Some(product) => update(product, &factor, |a, b| a * b),
            None => *side = Some(factor),
        };
        for item in positive.as_ordered_factors() {
            match item.node() {
                Node::Pow(base, exponent) if exponent.as_rat().is_some_and(Rat::is_negative) => {
                    let flipped = -exponent.as_rat().expect("a rational exponent");
                    let factor = if flipped.is_one() { self.value(base) } else { self.power(base, &Expr::num(Num::Rat(flipped))) };
                    times(&mut bottom, factor);
                }
                _ => times(&mut top, self.value(&item)),
            }
        }
        let mut out = top.unwrap_or(Value::Scalar(1.));
        if let Some(bottom) = bottom {
            update(&mut out, &bottom, |a, b| a / b);
        }
        if negative {
            let mut negated = Value::default();
            map_into(&mut negated, &out, |v| -v);
            out = negated;
        }
        out
    }
}

pub(crate) fn lambdify(expr: &Expr, columns: &Columns) -> Value {
    Printer { columns }.value(expr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Mat;
    use eqfind_core::expr::parse;

    fn row(text: &str, x: &[f64]) -> f64 {
        let columns = Columns::new(&Mat::from_rows(&[x, x]));
        match lambdify(&parse(text).unwrap(), &columns) {
            Value::Column(v) => v[0],
            Value::Scalar(v) => v,
        }
    }

    #[test]
    fn products_divide_once_and_round_their_rational_first() {
        let (a, b) = (0.1f64, 0.7f64);
        assert_eq!(row("x0/3", &[a, b]), (1. / 3.) * a);
        assert_eq!(row("7*x0/(2*x1)", &[a, b]), 3.5 * a / b);
        assert_eq!(row("-x0*x1/3", &[a, b]), -((1. / 3.) * a * b));
        assert_eq!(row("x1/x0**2", &[a, b]), b / (a * a));
        assert_eq!(row("x0**(-2)", &[a, b]), libm::pow(a, -2.));
        assert_eq!(row("x1/(3*x0)", &[a, b]), (1. / 3.) * b / a);
    }

    #[test]
    fn powers_match_special_cases() {
        let x = 1.1234567890123f64;
        assert_eq!(row("x0**3", &[x]), libm::pow(x, 3.));
        assert_eq!(row("x0**2", &[x]), x * x);
        assert_eq!(row("sqrt(x0)", &[x]), x.sqrt());
        assert_eq!(row("x0**(3/2)", &[x]), libm::pow(x, 1.5));
        assert_eq!(row("1/sqrt(x0)", &[x]), 1. / x.sqrt());
        assert_eq!(row("2**x0", &[x]), libm::pow(2., x));
        assert_eq!(row("x0**2.0", &[x]), x * x);
    }

    #[test]
    fn sums_add_in_display_order() {
        let (a, b, c) = (0.1f64, 0.2f64, 0.3f64);
        assert_eq!(row("x0 - 0.3 + x1*x2 - 2*x2", &[a, b, c]), a + b * c - 2. * c - 0.3);
        assert_eq!(row("x0 + 1 - x1", &[a, b, c]), a - b + 1.);
    }
}
