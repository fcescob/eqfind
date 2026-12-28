use std::cmp::Ordering;

use eqfind_core::expr::{ParseError, Special, parse, sympy_cmp};
use eqfind_core::{Expr, Fun, Node, Num, Rat};
use eqfind_mpmath::mpf::{self, Mpf, Round};
use num_bigint::{BigInt, BigUint};

type Key = (bool, BigUint, i64, i64, u64);

pub(crate) struct Reader {
    literals: Vec<Literal>,
}

struct Literal {
    nearest: u64,
    float: f64,
    number: (BigUint, i64, i64, u64),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Listed(u8),
    Named(&'static str),
}

fn class(node: &Node) -> Class {
    use Class::{Listed, Named};
    match node {
        Node::Num(Num::Rat(r)) if r.is_zero() => Listed(0),
        Node::Num(Num::Rat(r)) if r.is_one() => Listed(1),
        Node::Num(Num::Rat(r)) if *r == Rat::HALF => Listed(2),
        Node::Num(Num::Rat(r)) if *r == Rat::NEG_ONE => Listed(5),
        Node::Num(Num::Rat(r)) if r.is_integer() => Listed(7),
        Node::Num(Num::Rat(_)) => Listed(8),
        Node::Num(Num::Float(_)) => Listed(9),
        Node::Special(Special::Inf) => Listed(3),
        Node::Special(Special::Nan) => Listed(4),
        Node::Special(Special::NegInf) => Listed(6),
        Node::Special(Special::I) => Listed(12),
        Node::Special(Special::Zoo) => Named("ComplexInfinity"),
        Node::E => Listed(10),
        Node::Pi => Listed(11),
        Node::Sym(_) => Listed(13),
        Node::Pow(..) => Listed(15),
        Node::Mul(_) => Listed(16),
        Node::Add(_) => Listed(17),
        Node::Fun(Fun::Abs, _) => Listed(20),
        Node::Fun(f, _) => Named(f.name()),
    }
}

fn precision(dps: usize) -> u64 {
    ((dps.max(15) + 1) as f64 * 3.3219280948873626).round_ties_even() as u64
}

fn literal(integer: &str, fraction: Option<&str>, exponent: i64) -> Option<Literal> {
    let fraction_digits = fraction.unwrap_or("");
    let text = format!("{integer}.{fraction_digits}e{exponent}");
    let double: f64 = text.parse().ok()?;
    let digits = format!("{integer}{fraction_digits}");
    let significant = digits.trim_start_matches('0');
    let coefficient: BigInt = if significant.is_empty() { BigInt::from(0) } else { significant.parse().ok()? };
    let scale = exponent - fraction_digits.len() as i64;
    let ten = |power: u64| -> Option<BigInt> { Some(BigInt::from(10).pow(u32::try_from(power).ok()?)) };
    let (numerator, denominator) = if scale >= 0 { (coefficient * ten(scale as u64)?, BigInt::from(1)) } else { (coefficient, ten(scale.unsigned_abs())?) };
    let mut dps = significant.len().max(1);
    if fraction.is_none() && scale >= 0 {
        dps = dps.max(numerator.to_string().len());
    }
    let prec = precision(dps);
    let value = mpf::div(&Mpf::from_int(&numerator), &Mpf::from_int(&denominator), prec, Round::Nearest).ok()?;
    Some(Literal { nearest: double.to_bits(), float: value.to_f64(Round::Nearest), number: (value.mantissa(), value.exp_sat(), value.bc(), prec) })
}

impl Reader {
    pub(crate) fn new(text: &str) -> Reader {
        let bytes = text.as_bytes();
        let mut literals: Vec<Literal> = Vec::new();
        let mut at = 0;
        let digits = |from: usize| {
            let mut end = from;
            while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'_') {
                end += 1;
            }
            end
        };
        while at < bytes.len() {
            let byte = bytes[at];
            if byte.is_ascii_alphabetic() || byte == b'_' {
                while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                    at += 1;
                }
            } else if byte.is_ascii_digit() || (byte == b'.' && bytes.get(at + 1).is_some_and(u8::is_ascii_digit)) {
                let start = at;
                at = digits(at);
                let integer = text[start..at].replace('_', "");
                let mut fraction = None;
                if bytes.get(at) == Some(&b'.') {
                    let from = at + 1;
                    at = digits(from);
                    fraction = Some(text[from..at].replace('_', ""));
                }
                let mut exponent = None;
                if matches!(bytes.get(at), Some(b'e' | b'E')) {
                    let signed = at + 1;
                    let from = signed + usize::from(matches!(bytes.get(signed), Some(b'+' | b'-')));
                    if bytes.get(from).is_some_and(u8::is_ascii_digit) {
                        at = digits(from);
                        exponent = Some(text[signed..at].replace('_', "").parse::<i64>().unwrap_or(i64::MAX));
                    }
                }
                if (fraction.is_some() || exponent.is_some())
                    && let Some(read) = literal(&integer, fraction.as_deref(), exponent.unwrap_or(0))
                    && !literals.iter().any(|known| known.nearest == read.nearest)
                {
                    literals.push(read);
                }
            } else {
                at += 1;
            }
        }
        Reader { literals }
    }

    fn key(&self, x: f64) -> Key {
        let magnitude = x.abs().to_bits();
        match self.literals.iter().find(|known| known.nearest == magnitude) {
            Some(Literal { number: (mantissa, exponent, bits, prec), .. }) => (x < 0., mantissa.clone(), *exponent, *bits, *prec),
            None => {
                let exact = Mpf::from_f64(x.abs());
                (x < 0., exact.mantissa(), exact.exp_sat(), exact.bc(), 53)
            }
        }
    }

    pub(crate) fn float(&self, x: f64) -> f64 {
        match self.literals.iter().find(|known| known.nearest == x.abs().to_bits()) {
            Some(known) => known.float.copysign(x),
            None => x,
        }
    }

    pub(crate) fn numeric(&self, e: &Expr) -> Expr {
        if !e.has_float() {
            return e.clone();
        }
        let rebuilt = |args: &[Expr]| -> Option<Box<[Expr]>> {
            let new: Vec<Expr> = args.iter().map(|a| self.numeric(a)).collect();
            new.iter().zip(args).any(|(new, old)| new.addr() != old.addr()).then(|| new.into())
        };
        match e.node() {
            Node::Num(Num::Float(x)) => {
                let float = self.float(*x);
                if float.to_bits() == x.to_bits() { e.clone() } else { Expr::float(float) }
            }
            Node::Add(args) => rebuilt(args).map_or_else(|| e.clone(), |new| Expr::raw(Node::Add(new))),
            Node::Mul(args) => rebuilt(args).map_or_else(|| e.clone(), |new| Expr::raw(Node::Mul(new))),
            Node::Pow(base, exponent) => {
                let (new_base, new_exponent) = (self.numeric(base), self.numeric(exponent));
                if new_base.addr() == base.addr() && new_exponent.addr() == exponent.addr() { e.clone() } else { Expr::raw(Node::Pow(new_base, new_exponent)) }
            }
            Node::Fun(f, argument) => {
                let new = self.numeric(argument);
                if new.addr() == argument.addr() { e.clone() } else { Expr::raw(Node::Fun(*f, new)) }
            }
            _ => e.clone(),
        }
    }

    fn compare(&self, a: &Expr, b: &Expr) -> Ordering {
        if !a.has_float() && !b.has_float() {
            return sympy_cmp(a, b);
        }
        let by_class = class(a.node()).cmp(&class(b.node()));
        if by_class != Ordering::Equal {
            return by_class;
        }
        match (a.node(), b.node()) {
            (Node::Num(Num::Float(x)), Node::Num(Num::Float(y))) => self.key(*x).cmp(&self.key(*y)),
            (Node::Pow(b1, e1), Node::Pow(b2, e2)) => self.compare(b1, b2).then_with(|| self.compare(e1, e2)),
            (Node::Fun(_, x), Node::Fun(_, y)) => self.compare(x, y),
            (Node::Add(x), Node::Add(y)) | (Node::Mul(x), Node::Mul(y)) => x
                .len()
                .cmp(&y.len())
                .then_with(|| x.iter().zip(y.iter()).map(|(p, q)| self.compare(p, q)).find(|c| *c != Ordering::Equal).unwrap_or(Ordering::Equal)),
            _ => sympy_cmp(a, b),
        }
    }

    pub(crate) fn order(&self, e: &Expr) -> Expr {
        if !e.has_float() {
            return e.clone();
        }
        match e.node() {
            Node::Add(args) | Node::Mul(args) => {
                let mut ordered: Vec<Expr> = args.iter().map(|a| self.order(a)).collect();
                let lead = usize::from(ordered[0].is_num());
                ordered[lead..].sort_by(|a, b| self.compare(a, b));
                if ordered.iter().zip(args.iter()).all(|(new, old)| new.addr() == old.addr()) {
                    e.clone()
                } else if e.is_add() {
                    Expr::raw(Node::Add(ordered.into()))
                } else {
                    Expr::raw(Node::Mul(ordered.into()))
                }
            }
            Node::Pow(base, exponent) => {
                let (new_base, new_exponent) = (self.order(base), self.order(exponent));
                if new_base.addr() == base.addr() && new_exponent.addr() == exponent.addr() { e.clone() } else { Expr::raw(Node::Pow(new_base, new_exponent)) }
            }
            Node::Fun(f, argument) => {
                let ordered = self.order(argument);
                if ordered.addr() == argument.addr() { e.clone() } else { Expr::raw(Node::Fun(*f, ordered)) }
            }
            _ => e.clone(),
        }
    }
}

pub(crate) fn read(prior: &str) -> Result<(Expr, Reader), ParseError> {
    let reader = Reader::new(prior);
    let student = reader.order(&parse(prior)?);
    Ok((student, reader))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_have_the_precision_of_their_digits() {
        let reader = Reader::new("-5.7306008119646947e+164*x1/(x0 + 1.9704605607339443) + 37.111874865824454 + 0.5*x0 + 1e5");
        let key = |x: f64| {
            let (negative, mantissa, exponent, bits, prec) = reader.key(x);
            (negative, mantissa.to_string(), exponent, bits, prec)
        };
        assert_eq!(key(-5.730600811964695e164), (true, "358535594089908353".to_owned(), 489, 59, 60));
        assert_eq!(key(1.9704605607339443), (false, "1135893177224915219".to_owned(), -59, 60, 60));
        assert_eq!(key(37.111874865824454), (false, "668548103266989949".to_owned(), -54, 60, 60));
        assert_eq!(key(0.5), (false, "1".to_owned(), -1, 1, 53));
        assert_eq!(key(1e5), (false, "3125".to_owned(), 5, 12, 53));
        assert_eq!(key(0.1), (false, "3602879701896397".to_owned(), -55, 52, 53));
    }

    #[test]
    fn operands_take_the_order_of_their_literals() {
        let text = "-5.7306008119646947e+164*x1*(sin(x1 + 0.20030918689941402) + 0.060146989306361184)/((x0 + 1.9704605607339443)*(x0 + 37.111874865824454)**102.92742310681463) + 2.6668503137158268";
        let (student, _) = read(text).unwrap();
        let product = &student.args()[1];
        let printed: Vec<String> = product.args().iter().map(|a| a.to_string()).collect();
        assert_eq!(
            printed,
            [
                "-5.730600811964695e164",
                "x1",
                "(x0 + 37.111874865824454)**(-102.92742310681463)",
                "1/(x0 + 1.9704605607339443)",
                "sin(x1 + 0.20030918689941402) + 0.060146989306361184"
            ]
        );
        assert_eq!(student.to_string(), parse(text).unwrap().to_string());
    }

    #[test]
    fn a_sixteen_digit_literal_can_round_twice() {
        let reader = Reader::new("0.4741354096458161*sin(x1*x3) + 1.003225177403184*x0**2 + 1.00600311186235*x0*x3");
        let nearest: f64 = "0.4741354096458161".parse().unwrap();
        assert_eq!(nearest.to_bits(), 0x3fde583c0b937a5b);
        assert_eq!(reader.float(nearest).to_bits(), 0x3fde583c0b937a5c);
        assert_eq!(reader.float(-nearest).to_bits(), 0xbfde583c0b937a5c);
        assert_eq!(reader.float(1.003225177403184).to_bits(), 1.003225177403184f64.to_bits());
        assert_eq!(reader.float(1.00600311186235).to_bits(), 1.00600311186235f64.to_bits());
        assert_eq!(reader.float(0.1), 0.1);
    }

    #[test]
    fn the_numeric_twin_keeps_every_node_in_place() {
        let text = "x0*x1 + sin(0.4741354096458161*x0 + 1.003225177403184)";
        let (student, reader) = read(text).unwrap();
        let twin = reader.numeric(&student);
        assert_ne!(twin, student);
        assert_eq!(twin.floats().len(), 2);
        assert!(twin.floats().contains(&f64::from_bits(0x3fde583c0b937a5c)));
        assert!(twin.floats().contains(&1.003225177403184));
        assert_eq!(twin.count_ops(), student.count_ops());
        let (plain, reader) = read("x0*x1 + sin(1.003225177403184*x0)").unwrap();
        assert_eq!(reader.numeric(&plain).addr(), plain.addr());
    }

    #[test]
    fn formulas_without_floats_are_left_alone() {
        let (student, _) = read("3*x0*x1/4 + sin(x1)**2 - 7").unwrap();
        assert_eq!(student, parse("3*x0*x1/4 + sin(x1)**2 - 7").unwrap());
    }
}
