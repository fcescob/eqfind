use std::fmt;

use crate::build::{add_all, div, mul_all, neg, sub};
use crate::expr::{Expr, Fun, Node, Special};
use crate::funcs::fun;
use crate::power::pow;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub at: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.message, self.at)
    }
}

impl std::error::Error for ParseError {}

const MAX_DEPTH: usize = 512;

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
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

    fn sum(&mut self) -> Result<Expr, ParseError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.fail("expression nested too deeply");
        }
        let mut acc = self.product()?;
        loop {
            if self.eat("+") {
                let t = self.product()?;
                acc = add_all([acc, t]);
            } else if self.eat("-") {
                let t = self.product()?;
                acc = sub(&acc, &t);
            } else {
                break;
            }
        }
        self.depth -= 1;
        Ok(acc)
    }

    fn product(&mut self) -> Result<Expr, ParseError> {
        let mut acc = self.unary()?;
        loop {
            if self.eat("*") {
                let f = self.unary()?;
                acc = mul_all([acc, f]);
            } else if self.eat("/") {
                let f = self.unary()?;
                acc = div(&acc, &f);
            } else {
                break;
            }
        }
        Ok(acc)
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.fail("expression nested too deeply");
        }
        let out = if self.eat("-") {
            let inner = self.unary()?;
            neg(&inner)
        } else if self.eat("+") {
            self.unary()?
        } else {
            self.power()?
        };
        self.depth -= 1;
        Ok(out)
    }

    fn power(&mut self) -> Result<Expr, ParseError> {
        let base = self.atom()?;
        if self.eat("**") {
            let exponent = self.unary()?;
            return Ok(pow(&base, &exponent));
        }
        Ok(base)
    }

    fn number(&mut self) -> Result<Expr, ParseError> {
        let start = self.at;
        let digits = |p: &mut Self| {
            while p.at < p.text.len() && (p.text[p.at].is_ascii_digit() || p.text[p.at] == b'_') {
                p.at += 1;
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
        let token: String = std::str::from_utf8(&self.text[start..self.at]).unwrap().replace('_', "");
        if float {
            return match token.parse::<f64>() {
                Ok(x) => Ok(Expr::float(x)),
                Err(_) => self.fail("malformed number"),
            };
        }
        match token.parse::<i128>() {
            Ok(n) => Ok(Expr::int(n)),
            Err(_) => match token.parse::<f64>() {
                Ok(x) => Ok(Expr::float(x)),
                Err(_) => self.fail("malformed number"),
            },
        }
    }

    fn arguments(&mut self) -> Result<(Vec<Expr>, bool), ParseError> {
        let mut args = Vec::new();
        let mut held = false;
        if self.eat(")") {
            return Ok((args, held));
        }
        loop {
            self.skip();
            if self.text[self.at..].starts_with(b"evaluate") {
                let mark = self.at;
                self.at += "evaluate".len();
                if self.eat("=") {
                    held = if self.eat("False") {
                        true
                    } else if self.eat("True") {
                        false
                    } else {
                        return self.fail("expected True or False");
                    };
                    return if self.eat(")") { Ok((args, held)) } else { self.fail("expected ')'") };
                }
                self.at = mark;
            }
            args.push(self.sum()?);
            if self.eat(")") {
                return Ok((args, held));
            }
            if !self.eat(",") {
                return self.fail("expected ',' or ')'");
            }
        }
    }

    fn call(&mut self, name: &str) -> Result<Expr, ParseError> {
        let (args, held) = self.arguments()?;
        let unary = |f: Fun| match args.as_slice() {
            [a] if held => Ok(Expr::raw(Node::Fun(f, a.clone()))),
            [a] => Ok(fun(f, a)),
            _ => Err(format!("{name} takes one argument")),
        };
        let int = |e: &Expr| e.as_rat().filter(|r| r.is_integer()).map(|r| r.numer()).ok_or_else(|| format!("{name} needs integer arguments"));
        let many = |sum: bool| -> Result<Expr, String> {
            Ok(match (held, sum) {
                (true, _) if args.len() < 2 => args.first().cloned().unwrap_or_else(|| if sum { Expr::zero() } else { Expr::one() }),
                (true, true) => Expr::raw(Node::Add(args.clone().into())),
                (true, false) => Expr::raw(Node::Mul(args.clone().into())),
                (false, true) => add_all(args.iter().cloned()),
                (false, false) => mul_all(args.iter().cloned()),
            })
        };
        let out = match name {
            "exp" => unary(Fun::Exp),
            "log" | "ln" => unary(Fun::Log),
            "sin" => unary(Fun::Sin),
            "cos" => unary(Fun::Cos),
            "tan" => unary(Fun::Tan),
            "asin" | "arcsin" => unary(Fun::Asin),
            "acos" | "arccos" => unary(Fun::Acos),
            "atan" | "arctan" => unary(Fun::Atan),
            "sinh" => unary(Fun::Sinh),
            "cosh" => unary(Fun::Cosh),
            "tanh" => unary(Fun::Tanh),
            "asinh" | "arcsinh" => unary(Fun::Asinh),
            "acosh" | "arccosh" => unary(Fun::Acosh),
            "atanh" | "arctanh" => unary(Fun::Atanh),
            "Abs" | "abs" => unary(Fun::Abs),
            "sign" => unary(Fun::Sign),
            "floor" => unary(Fun::Floor),
            "ceiling" | "ceil" => unary(Fun::Ceiling),
            "sqrt" => match args.as_slice() {
                [a] => Ok(a.sqrt()),
                _ => Err("sqrt takes one argument".into()),
            },
            "cbrt" => match args.as_slice() {
                [a] => Ok(a.cbrt()),
                _ => Err("cbrt takes one argument".into()),
            },
            "Rational" => match args.as_slice() {
                [p] => Ok(p.clone()),
                [p, q] => int(p).and_then(|p| Ok(Expr::rat(p, int(q)?))),
                _ => Err("Rational takes one or two arguments".into()),
            },
            "Integer" | "Float" => match args.as_slice() {
                [a] | [a, _] => Ok(a.clone()),
                _ => Err(format!("{name} takes a value")),
            },
            "Pow" => match args.as_slice() {
                [b, e] if held => Ok(Expr::raw(Node::Pow(b.clone(), e.clone()))),
                [b, e] => Ok(pow(b, e)),
                _ => Err("Pow takes two arguments".into()),
            },
            "Add" => many(true),
            "Mul" => many(false),
            _ => Err(format!("unknown function {name}")),
        };
        out.or_else(|message| self.fail(message))
    }

    fn atom(&mut self) -> Result<Expr, ParseError> {
        let Some(c) = self.peek() else { return self.fail("unexpected end of expression") };
        if c == b'(' {
            self.at += 1;
            let inner = self.sum()?;
            return if self.eat(")") { Ok(inner) } else { self.fail("expected ')'") };
        }
        if c.is_ascii_digit() || c == b'.' {
            return self.number();
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = self.at;
            while self.at < self.text.len() && (self.text[self.at].is_ascii_alphanumeric() || self.text[self.at] == b'_') {
                self.at += 1;
            }
            let name = std::str::from_utf8(&self.text[start..self.at]).unwrap().to_owned();
            if self.eat("(") {
                return self.call(&name);
            }
            return Ok(match name.as_str() {
                "pi" => Expr::pi(),
                "E" => Expr::e(),
                "nan" => Expr::nan(),
                "oo" | "inf" => Expr::special(Special::Inf),
                "zoo" => Expr::special(Special::Zoo),
                "I" => Expr::special(Special::I),
                _ => Expr::symbol(&name),
            });
        }
        self.fail(format!("unexpected character {:?}", c as char))
    }
}

pub fn parse(text: &str) -> Result<Expr, ParseError> {
    let mut p = Parser { text: text.as_bytes(), at: 0, depth: 0 };
    let out = p.sum()?;
    p.skip();
    if p.at != p.text.len() {
        return p.fail("unexpected trailing text");
    }
    Ok(out)
}

impl std::str::FromStr for Expr {
    type Err = ParseError;

    fn from_str(s: &str) -> Result<Expr, ParseError> {
        parse(s)
    }
}
