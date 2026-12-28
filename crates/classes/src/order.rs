use std::cell::OnceCell;
use std::cmp::Ordering;
use std::collections::HashMap;

use eqfind_core::{Expr, Fun, Node, Num, Rat};
use eqfind_mpmath::mpf::{self, Mpf, Round};
use num_bigint::{BigInt, BigUint};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    negative: bool,
    mantissa: BigUint,
    exponent: i64,
    bits: i64,
    precision: u64,
}

impl Key {
    fn new(value: &Mpf, negative: bool, precision: u64) -> Key {
        Key { negative: negative && !value.is_zero(), mantissa: value.mantissa(), exponent: value.exp_sat(), bits: value.bc(), precision }
    }

    fn of_double(x: f64) -> Key {
        Key::new(&Mpf::from_f64(x.abs()), x < 0., 53)
    }
}

fn precision(dps: u64) -> u64 {
    (((dps + 1) as f64 * 3.3219280948873626).round_ties_even() as u64).max(1)
}

fn literal(whole: &str, fraction: &str, exponent: i64, dotted: bool) -> Option<(Mpf, u64)> {
    let digits = format!("{whole}{fraction}");
    let coefficient = BigInt::parse_bytes(digits.as_bytes(), 10)?;
    let exponent = exponent - fraction.len() as i64;
    let ten = BigInt::from(10);
    let mut dps = digits.trim_start_matches('0').len().max(1) as u64;
    if exponent >= 0 && !dotted {
        dps = dps.max((&coefficient * ten.pow(exponent as u32)).to_string().len() as u64);
    }
    let precision = precision(dps.max(15));
    let value = if exponent >= 0 {
        mpf::pos(&Mpf::from_int(&(&coefficient * ten.pow(exponent as u32))), precision, Round::Nearest)
    } else {
        mpf::div(&Mpf::from_int(&coefficient), &Mpf::from_int(&ten.pow((-exponent) as u32)), precision, Round::Nearest).ok()?
    };
    Some((value, precision))
}

pub(crate) struct Reading {
    literals: Vec<(f64, Mpf, u64)>,
    by_double: HashMap<u64, Key>,
    products: OnceCell<HashMap<u64, Key>>,
}

impl Reading {
    pub fn new(text: &str) -> Reading {
        let bytes = text.as_bytes();
        let mut literals: Vec<(f64, Mpf, u64)> = Vec::new();
        let mut by_double = HashMap::new();
        let mut at = 0;
        let run = |mut at: usize| {
            while at < bytes.len() && bytes[at].is_ascii_digit() {
                at += 1;
            }
            at
        };
        while at < bytes.len() {
            let c = bytes[at];
            if c.is_ascii_alphabetic() || c == b'_' {
                while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                    at += 1;
                }
                continue;
            }
            if !(c.is_ascii_digit() || (c == b'.' && bytes.get(at + 1).is_some_and(u8::is_ascii_digit))) {
                at += 1;
                continue;
            }
            let start = at;
            at = run(at);
            let whole = &text[start..at];
            let mut dotted = false;
            let mut fraction = "";
            if bytes.get(at) == Some(&b'.') {
                dotted = true;
                let end = run(at + 1);
                fraction = &text[at + 1..end];
                at = end;
            }
            let mut exponent = None;
            if matches!(bytes.get(at), Some(b'e' | b'E')) {
                let sign = usize::from(matches!(bytes.get(at + 1), Some(b'+' | b'-')));
                let end = run(at + 1 + sign);
                if end > at + 1 + sign {
                    exponent = text[at + 1..end].parse::<i64>().ok();
                    at = end;
                }
            }
            if !dotted && exponent.is_none() {
                continue;
            }
            if let Some(exponent) = Some(exponent.unwrap_or(0)).filter(|e| e.abs() < 1024)
                && let Ok(double) = text[start..at].parse::<f64>()
                && double.is_finite()
                && let Some((value, precision)) = literal(whole, fraction, exponent, dotted)
                && !by_double.contains_key(&double.to_bits())
            {
                by_double.insert(double.to_bits(), Key::new(&value, false, precision));
                literals.push((double, value, precision));
            }
        }
        Reading { literals, by_double, products: OnceCell::new() }
    }

    fn key(&self, x: f64) -> Key {
        let bits = x.abs().to_bits();
        let found = self.by_double.get(&bits).or_else(|| {
            let products = self.products.get_or_init(|| {
                let mut products = HashMap::new();
                for (i, (a, p, m)) in self.literals.iter().enumerate() {
                    for (b, q, n) in &self.literals[i..] {
                        let precision = *m.max(n);
                        products.entry((a * b).to_bits()).or_insert_with(|| Key::new(&mpf::mul(p, q, precision, Round::Nearest), false, precision));
                    }
                }
                products
            });
            products.get(&bits)
        });
        match found {
            Some(key) => Key { negative: x < 0., ..key.clone() },
            None => Key::of_double(x),
        }
    }

    fn compare(&self, a: &Expr, b: &Expr) -> Ordering {
        class(a.node()).cmp(&class(b.node())).then_with(|| match (a.node(), b.node()) {
            (Node::Num(Num::Rat(x)), Node::Num(Num::Rat(y))) => x.numer().cmp(&y.numer()).then_with(|| x.denom().cmp(&y.denom())),
            (Node::Num(Num::Float(x)), Node::Num(Num::Float(y))) => self.key(*x).cmp(&self.key(*y)),
            (Node::Sym(x), Node::Sym(y)) => x.name().cmp(&y.name()),
            (Node::Pow(b1, e1), Node::Pow(b2, e2)) => self.compare(b1, b2).then_with(|| self.compare(e1, e2)),
            (Node::Fun(_, x), Node::Fun(_, y)) => self.compare(x, y),
            (Node::Add(x), Node::Add(y)) | (Node::Mul(x), Node::Mul(y)) => x
                .len()
                .cmp(&y.len())
                .then_with(|| x.iter().zip(y.iter()).map(|(p, q)| self.compare(p, q)).find(|c| *c != Ordering::Equal).unwrap_or(Ordering::Equal)),
            _ => Ordering::Equal,
        })
    }

    pub fn form(&self, e: &Expr) -> Expr {
        if !e.has_float() {
            return e.clone();
        }
        match e.node() {
            Node::Add(args) | Node::Mul(args) => {
                let mut args: Vec<Expr> = args.iter().map(|a| self.form(a)).collect();
                args.sort_by(|a, b| self.compare(a, b));
                Expr::raw(if e.is_add() { Node::Add(args.into()) } else { Node::Mul(args.into()) })
            }
            Node::Pow(base, exponent) => Expr::raw(Node::Pow(self.form(base), self.form(exponent))),
            Node::Fun(f, a) => Expr::raw(Node::Fun(*f, self.form(a))),
            _ => e.clone(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Listed(u8),
    Named(&'static str),
}

fn class(node: &Node) -> Class {
    use Class::{Listed, Named};
    use eqfind_core::expr::Special;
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

#[cfg(test)]
mod tests {
    use eqfind_core::expr::parse;

    use super::*;

    #[test]
    fn a_literal_has_the_precision_of_its_digits() {
        let key = |whole: &str, fraction: &str, exponent: i64, dotted: bool| {
            let (value, precision) = literal(whole, fraction, exponent, dotted).unwrap();
            Key::new(&value, false, precision)
        };
        assert_eq!(key("0", "1", 0, true), Key::of_double(0.1));
        let long = key("0", "10000000000000001", 0, true);
        assert_eq!(long.precision, 60);
        assert_ne!(long.mantissa, Key::of_double(0.1).mantissa);
        assert_eq!(key("1", "", 20, false).precision, precision(21));
    }

    #[test]
    fn terms_follow_the_mantissas_of_their_literals() {
        let text = "0.30000000000000004*x0 + 0.1*x1";
        let reading = Reading::new(text);
        assert_eq!(reading.literals.len(), 2);
        assert_eq!(reading.key(0.30000000000000004 * 0.1).precision, 60);
        assert_eq!(reading.key(0.7).precision, 53);
        let formed = reading.form(&parse(text).unwrap());
        let mut sorted: Vec<Expr> = formed.add_args().to_vec();
        sorted.sort_by(|a, b| reading.compare(a, b));
        assert_eq!(formed.add_args(), sorted);
        let exact = parse("x10*x2 + sin(x1)/3").unwrap();
        assert_eq!(Reading::new("x10*x2 + sin(x1)/3").form(&exact), exact);
    }
}
