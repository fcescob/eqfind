use eqfind_core::expr::{ParseError, Special, fun, neg};
use eqfind_core::{Expr, Fun, Node};
use eqfind_mpmath::mpf::{self, Mpf, Round};
use num_bigint::BigInt;

use crate::support::absolute;

const MAX_DEPTH: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Call {
    Add,
    Mul,
    Other,
}

struct Term {
    expr: Expr,
    call: Call,
}

impl Term {
    fn other(expr: Expr) -> Term {
        Term { expr, call: Call::Other }
    }

    fn into_operands(self, kind: Call, operands: &mut Vec<Expr>) {
        if self.call == kind { operands.extend(self.expr.args().iter().cloned()) } else { operands.push(self.expr) }
    }
}

struct Reader<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
}

impl Reader<'_> {
    fn fail<T>(&self, message: impl Into<String>) -> Result<T, ParseError> {
        Err(ParseError { at: self.at, message: message.into() })
    }

    fn skip(&mut self) {
        while self.at < self.text.len() && self.text[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.text.get(self.at).copied()
    }

    fn eat(&mut self, token: &str) -> bool {
        self.skip();
        if self.text[self.at..].starts_with(token.as_bytes()) {
            self.at += token.len();
            true
        } else {
            false
        }
    }

    fn descend(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH { self.fail("expression nested too deeply") } else { Ok(()) }
    }

    fn sum(&mut self) -> Result<Term, ParseError> {
        self.descend()?;
        let mut left = self.product()?;
        loop {
            let subtract = if self.eat("+") {
                false
            } else if self.eat("-") {
                true
            } else {
                break;
            };
            let right = self.product()?;
            let mut operands = Vec::new();
            left.into_operands(Call::Add, &mut operands);
            if subtract {
                operands.push(Expr::raw(Node::Mul([Expr::int(-1), right.expr].into())));
            } else {
                right.into_operands(Call::Add, &mut operands);
            }
            left = Term { expr: Expr::raw(Node::Add(operands.into())), call: Call::Add };
        }
        self.depth -= 1;
        Ok(left)
    }

    fn product(&mut self) -> Result<Term, ParseError> {
        let mut left = self.unary()?;
        loop {
            let divide = if self.eat("*") {
                false
            } else if self.eat("/") {
                true
            } else {
                break;
            };
            let right = self.unary()?;
            let mut operands = Vec::new();
            left.into_operands(Call::Mul, &mut operands);
            if divide {
                operands.push(Expr::raw(Node::Pow(right.expr, Expr::int(-1))));
            } else {
                right.into_operands(Call::Mul, &mut operands);
            }
            left = Term { expr: Expr::raw(Node::Mul(operands.into())), call: Call::Mul };
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Term, ParseError> {
        self.descend()?;
        let out = if self.eat("-") {
            Term::other(neg(&self.unary()?.expr))
        } else if self.eat("+") {
            Term::other(self.unary()?.expr)
        } else {
            self.power()?
        };
        self.depth -= 1;
        Ok(out)
    }

    fn power(&mut self) -> Result<Term, ParseError> {
        let base = self.atom()?;
        if self.eat("**") || self.eat("^") {
            let exponent = self.unary()?;
            return Ok(Term::other(Expr::raw(Node::Pow(base.expr, exponent.expr))));
        }
        Ok(base)
    }

    fn number(&mut self) -> Result<Expr, ParseError> {
        let start = self.at;
        let digits = |r: &mut Self| {
            while r.at < r.text.len() && (r.text[r.at].is_ascii_digit() || r.text[r.at] == b'_') {
                r.at += 1;
            }
        };
        digits(self);
        let mut float = false;
        if self.text.get(self.at) == Some(&b'.') {
            float = true;
            self.at += 1;
            digits(self);
        }
        if matches!(self.text.get(self.at), Some(b'e' | b'E')) {
            let mark = self.at;
            self.at += 1;
            if matches!(self.text.get(self.at), Some(b'+' | b'-')) {
                self.at += 1;
            }
            if self.text.get(self.at).is_some_and(u8::is_ascii_digit) {
                float = true;
                digits(self);
            } else {
                self.at = mark;
            }
        }
        let token: String = self.text[start..self.at].iter().filter(|b| **b != b'_').map(|b| *b as char).collect();
        if !float && let Ok(n) = token.parse::<i128>() {
            return Ok(Expr::int(n));
        }
        match literal(&token) {
            Some(x) => Ok(Expr::float(x)),
            None => self.fail("malformed number"),
        }
    }

    fn call(&mut self, name: &str) -> Result<Expr, ParseError> {
        let argument = self.sum()?.expr;
        if !self.eat(")") {
            let message = if self.peek() == Some(b',') { format!("{name} takes one argument") } else { "expected ')'".into() };
            return self.fail(message);
        }
        let held = |f: Fun| Expr::raw(Node::Fun(f, argument.clone()));
        Ok(match name {
            "exp" => held(Fun::Exp),
            "log" | "ln" => held(Fun::Log),
            "sin" => held(Fun::Sin),
            "cos" => held(Fun::Cos),
            "tan" => held(Fun::Tan),
            "asin" => held(Fun::Asin),
            "acos" => held(Fun::Acos),
            "atan" => held(Fun::Atan),
            "sinh" => held(Fun::Sinh),
            "cosh" => held(Fun::Cosh),
            "tanh" => held(Fun::Tanh),
            "asinh" => held(Fun::Asinh),
            "acosh" => held(Fun::Acosh),
            "atanh" => held(Fun::Atanh),
            "Abs" => held(Fun::Abs),
            "sign" => held(Fun::Sign),
            "sqrt" => Expr::raw(Node::Pow(argument, Expr::half())),
            "cbrt" => Expr::raw(Node::Pow(argument, Expr::rat(1, 3))),
            "floor" | "ceiling" => {
                let regrouped = if argument.is_add() { Expr::sum(argument.args().iter().cloned()) } else { argument };
                fun(if name == "floor" { Fun::Floor } else { Fun::Ceiling }, &regrouped)
            }
            "abs" => absolute(&argument),
            _ => return self.fail(format!("unknown function {name}")),
        })
    }

    fn atom(&mut self) -> Result<Term, ParseError> {
        let Some(c) = self.peek() else { return self.fail("unexpected end of expression") };
        if c == b'(' {
            self.at += 1;
            let inner = self.sum()?;
            return if self.eat(")") { Ok(inner) } else { self.fail("expected ')'") };
        }
        if c.is_ascii_digit() || c == b'.' {
            return self.number().map(Term::other);
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = self.at;
            while self.at < self.text.len() && (self.text[self.at].is_ascii_alphanumeric() || self.text[self.at] == b'_') {
                self.at += 1;
            }
            let name: String = self.text[start..self.at].iter().map(|b| *b as char).collect();
            if self.eat("(") {
                return self.call(&name).map(Term::other);
            }
            return Ok(Term::other(match name.as_str() {
                "pi" => Expr::pi(),
                "E" => Expr::e(),
                "nan" => Expr::nan(),
                "oo" => Expr::special(Special::Inf),
                "zoo" => Expr::special(Special::Zoo),
                "I" => Expr::special(Special::I),
                _ => Expr::symbol(&name),
            }));
        }
        self.fail(format!("unexpected character {:?}", c as char))
    }
}

fn literal(token: &str) -> Option<f64> {
    let direct: f64 = token.parse().ok()?;
    let (mantissa, exponent) = token.split_once(['e', 'E']).unwrap_or((token, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}");
    let significant = digits.trim_start_matches('0').len().max(1);
    if significant <= 15 || !direct.is_finite() || direct == 0. {
        return Some(direct);
    }
    let precision = ((significant + 1) as f64 * 3.321_928_094_887_362_6).round() as u64;
    let power: i64 = exponent.parse::<i64>().ok()? - fraction.len() as i64;
    let digits: BigInt = digits.parse().ok()?;
    let ten = |n: u64| u32::try_from(n).ok().map(|n| BigInt::from(10).pow(n));
    let (top, bottom) = if power >= 0 { (digits * ten(power.unsigned_abs())?, BigInt::from(1)) } else { (digits, ten(power.unsigned_abs())?) };
    let wide = mpf::div(&Mpf::from_int(&top), &Mpf::from_int(&bottom), precision, Round::Nearest).ok()?;
    Some(wide.to_f64(Round::Nearest))
}

pub(crate) fn read(text: &str) -> Result<Expr, ParseError> {
    let mut reader = Reader { text: text.as_bytes(), at: 0, depth: 0 };
    let out = reader.sum()?;
    reader.skip();
    if reader.at != reader.text.len() {
        return reader.fail("unexpected trailing text");
    }
    Ok(out.expr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_add(args: &[Expr]) -> Expr {
        Expr::raw(Node::Add(args.into()))
    }

    fn raw_mul(args: &[Expr]) -> Expr {
        Expr::raw(Node::Mul(args.into()))
    }

    fn raw_pow(base: Expr, exponent: Expr) -> Expr {
        Expr::raw(Node::Pow(base, exponent))
    }

    #[test]
    fn operators_stay_as_written() {
        let (x, y) = (Expr::sym(0), Expr::sym(1));
        assert_eq!(read("x0 - 2.5").unwrap(), raw_add(&[x.clone(), raw_mul(&[Expr::int(-1), Expr::float(2.5)])]));
        assert_eq!(read("x0/x1/2").unwrap(), raw_mul(&[x.clone(), raw_pow(y.clone(), Expr::int(-1)), raw_pow(Expr::int(2), Expr::int(-1))]));
        assert_eq!(read("x0*(x1*2)").unwrap(), raw_mul(&[x.clone(), y.clone(), Expr::int(2)]));
        assert_eq!(read("x0 + (x1 - 1)").unwrap(), raw_add(&[x.clone(), y.clone(), raw_mul(&[Expr::int(-1), Expr::int(1)])]));
        assert_eq!(read("x0 - x1*x0").unwrap(), raw_add(&[x.clone(), raw_mul(&[Expr::int(-1), raw_mul(&[y.clone(), x.clone()])])]));
        assert_eq!(read("x0**(1/3)").unwrap(), raw_pow(x.clone(), raw_mul(&[Expr::int(1), raw_pow(Expr::int(3), Expr::int(-1))])));
        assert_eq!(read("x0^x1^2").unwrap(), read("x0**x1**2").unwrap());
        assert_eq!(read("1/sqrt(x0)").unwrap(), raw_mul(&[Expr::int(1), raw_pow(raw_pow(x.clone(), Expr::half()), Expr::int(-1))]));
    }

    #[test]
    fn a_unary_minus_runs() {
        let (x, y) = (Expr::sym(0), Expr::sym(1));
        assert_eq!(read("-x0*x1").unwrap(), raw_mul(&[raw_mul(&[Expr::int(-1), x.clone()]), y.clone()]));
        assert_eq!(read("-(x0*x1)").unwrap(), raw_mul(&[Expr::int(-1), x.clone(), y.clone()]));
        assert_eq!(read("-(2.5*x0)").unwrap(), raw_mul(&[Expr::float(-2.5), x.clone()]));
        assert_eq!(read("--x0").unwrap(), x);
        assert_eq!(read("-(x0 + 1)").unwrap(), raw_add(&[Expr::int(-1), raw_mul(&[Expr::int(-1), x.clone()])]));
        assert_eq!(read("x0**-2").unwrap(), raw_pow(x.clone(), Expr::int(-2)));
        assert_eq!(read("x0 + +(x0 + x1)").unwrap(), raw_add(&[x.clone(), raw_add(&[x.clone(), y.clone()])]));
    }

    #[test]
    fn long_literals_are_rounded_twice() {
        assert_eq!(read("0.1140330902064376").unwrap(), Expr::float(0.11403309020643759));
        assert_eq!(read("0.11403309020643759").unwrap(), Expr::float(0.11403309020643759));
        assert_eq!(read("0.114033090206437").unwrap(), Expr::float(0.114033090206437));
        assert_eq!(read("4.28397170892992e-6").unwrap(), Expr::float(4.28397170892992e-6));
        assert_eq!(read("1.2345678901234567e300").unwrap(), Expr::float(1.2345678901234567e300));
    }

    #[test]
    fn what_is_not_a_formula_is_refused() {
        assert!(read("").is_err());
        assert!(read("x0 +").is_err());
        assert!(read("erf(x0)").is_err());
        assert!(read("x0 // 2").is_err());
        assert!(read("sin(x0, x1)").is_err());
    }
}
